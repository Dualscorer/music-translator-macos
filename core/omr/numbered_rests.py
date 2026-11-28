"""Reconcile numbered rest symbols with MusicXML using source page and row boundaries."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from fractions import Fraction
from functools import lru_cache
from pathlib import Path
import tempfile
import xml.etree.ElementTree as ET

import pymupdf

from core.notation.musicxml_wedges import read_musicxml_bytes
from insitu.pdf_structure import extract_staves, measure_numbers, staff_barlines
from .multirest_collapse import _absorb_attributes, _read_state
from .vector_tempos import _page_marks, printed_rest_strokes, printed_rest_info


def _xml_break(measure, name):
    return any(mark.get(name) == 'yes' for mark in measure.findall('print'))


def _split(measures, *, by_page=False):
    groups = []
    for i, measure in enumerate(measures):
        if not groups or _xml_break(measure, 'new-page') or (
                not by_page and _xml_break(measure, 'new-system')):
            groups.append([])
        groups[-1].append((i, measure))
    return groups


def _full_rest(measure):
    if measure.get('implicit') == 'yes':
        return False
    notes = measure.findall('note')
    if len(notes) != 1 or measure.find('backup') is not None or measure.find('forward') is not None:
        return False
    rest = notes[0].find('rest')
    return (rest is not None and rest.get('measure') == 'yes'
            and notes[0].find('duration') is not None
            and notes[0].find('grace') is None)


def _pitched_cell(measure):
    return any(n.find('pitch') is not None or n.find('unpitched') is not None
               for n in measure.findall('note'))


def _empty_rest_cell(measure):
    # Homr can emit a layout-only measure for a drawn long rest.
    return (measure.get('implicit') != 'yes'
            and all(child.tag in {'print', 'attributes', 'direction', 'barline'} for child in measure))


def _bare_rest(measure):
    return (_full_rest(measure) and all(child.tag == 'note' for child in measure)
            and all(child.tag in {'rest', 'duration', 'type', 'voice', 'staff'} for child in measure[0]))


def _rest_style(measure):
    marks = measure.findall('attributes/measure-style/multiple-rest')
    if not marks:
        return None
    text = (marks[0].text or '').strip()
    return (int(text) if len(text) <= 3 and text.isascii() and text.isdigit()
            and len(marks) == 1 and 2 <= int(text) <= 999 else 0)


def _matching_line(block, slots, *, recognize):
    """Count up to two complete mappings. Apply a repair only if it is unique."""
    measures = [m for _, m in block]

    @lru_cache(maxsize=None)
    def search(slot, index):
        if slot == len(slots):
            return ((),) if index == len(measures) else ()
        count, heads = slots[slot]
        ordinary = index < len(measures) and (not heads or _pitched_cell(measures[index]))
        if count is None:
            lengths = (1,) if ordinary else ()
        else:
            lengths = [0]
            if index < len(measures) and (_full_rest(measures[index]) or _empty_rest_cell(measures[index])
                                          or (recognize and not _pitched_cell(measures[index]))):
                style = _rest_style(measures[index])
                if style in (None, count) or recognize:
                    lengths.append(1)
                    if (_full_rest(measures[index]) and index + count <= len(measures)
                            and all(_bare_rest(m) for m in measures[index + 1:index + count])):
                        lengths.append(count)
                    if recognize:
                        max_k = min(count, len(measures) - index)
                        for k in range(2, max_k + 1):
                            if k in lengths:
                                continue
                            if all((_full_rest(m) or _empty_rest_cell(m) or not _pitched_cell(m))
                                   for m in measures[index + 1:index + k]):
                                lengths.append(k)
                            else:
                                break
        paths = []
        for length in lengths:
            for tail in search(slot + 1, index + length):
                paths.append((length, *tail))
                if len(paths) == 2:
                    return tuple(paths)
        return tuple(paths)

    # Normal case. A source line already matching cell-for-cell should not
    # be reinterpreted as a mixture of missing and expanded rest groups.
    # In recognize mode, a vector-verified H-bar rest with printed digit and
    # zero vector noteheads overrides a stray Homr hallucinated pitch in that cell.
    if len(measures) == len(slots) and all(
            (True if recognize else (_full_rest(m) or _empty_rest_cell(m))) if count else
            (not heads or _pitched_cell(m)) for m, (count, heads) in zip(measures, slots)):
        return (1,) * len(slots)
    if len(slots) > 100:
        return None
    if not any(heads for _, heads in slots) and len(slots) > 1:
        # Pure-rest systems in recognize mode (zero vector noteheads and zero
        # pitched OMR measures) have no note-to-bar alignment ambiguity:
        # collapsing all rest cells onto the exact PDF slot grid is unique up to
        # rest-cell partitioning.
        if (recognize and any(count for count, _ in slots)
                and not any(_pitched_cell(m) for m in measures)):
            if len(measures) >= len(slots):
                extra = len(measures) - len(slots)
                rest_positions = [i for i, (c, _) in enumerate(slots) if c]
                absorb_at = rest_positions[-1]
                return tuple(1 + (extra if i == absorb_at else 0) for i in range(len(slots)))
            if len(measures) < len(slots):
                # Fewer OMR rest cells than PDF slots: assign 1 to the first
                # len(measures) slots and insert whole rests for the remaining.
                return tuple(1 if i < len(measures) else 0 for i in range(len(slots)))
        # Without font-verified heads, only repair a row with a surviving
        # pitched anchor. The numbered symbol still fixes its own cell.
        if not any(_pitched_cell(m) for m in measures):
            return None
    paths = search(0, 0)
    return paths[0] if len(paths) == 1 else None


def _whole_rest(number, state):
    divisions, beats, beat_type = state
    duration = Fraction(divisions * beats * 4, beat_type)
    if duration.denominator != 1 or duration <= 0:
        return None
    measure = ET.Element('measure', {'number': number})
    note = ET.SubElement(measure, 'note')
    ET.SubElement(note, 'rest', {'measure': 'yes'})
    ET.SubElement(note, 'duration').text = str(duration.numerator)
    return measure


def _remove_rest_style(measure):
    for attributes in measure.findall('attributes'):
        for style in list(attributes.findall('measure-style')):
            for mark in list(style.findall('multiple-rest')):
                style.remove(mark)
            if not len(style):
                attributes.remove(style)


def _prepare_line(block, slots, states, *, recognize):
    lengths = _matching_line(block, slots, recognize=recognize)
    if lengths is None:
        return None
    measures, counts, actions = [], {}, []
    cursor = 0
    for slot, (take, (count, _)) in enumerate(zip(lengths, slots), 1):
        index, original = block[min(cursor, len(block) - 1)]
        if take:
            measure = original
        else:
            state = states[index] if index else states[1]
            if cursor == len(block):
                state = states[index + 1]
            label = original.get('number', str(index + 1))
            measure = _whole_rest(f'{label}-rest-{slot}', state)
            if measure is None:
                return None
        if count:
            empty = take == 1 and _empty_rest_cell(measure)
            non_full_rest = take >= 1 and recognize and not _full_rest(measure)
            declared = _rest_style(measure)
            conflict = declared not in (None, count)
            if conflict and not recognize:
                actions.append((slot, ('count_conflict_review', declared)))
                measures.append(measure)
                cursor += take
                continue
            if take != 1 or empty or non_full_rest or declared is not None:
                measure = deepcopy(measure)
                if take > 1:
                    for _, victim in block[cursor + 1:cursor + take]:
                        _absorb_attributes(measure, deepcopy(victim))
                if empty or non_full_rest:
                    inferred = _whole_rest(measure.get('number', str(index + 1)), states[index + 1])
                    if inferred is None:
                        return None
                    for old_note in list(measure.findall('note')):
                        measure.remove(old_note)
                    barline = measure.find("barline[@location='right']")
                    at = list(measure).index(barline) if barline is not None else len(measure)
                    measure.insert(at, inferred[0])
                # This XML is for one-box-per-cell alignment. The number is
                # recorded with its source position and used during export.
                _remove_rest_style(measure)
            if not take:
                if index == 0 and not cursor:
                    for attrs in reversed(original.findall('attributes')):
                        measure.insert(0, deepcopy(attrs))
                    _remove_rest_style(measure)
            status = ('rest_inserted' if not take else 'omr_count_corrected' if conflict else
                      'empty_cell_completed' if empty else 'expanded_rest_collapsed' if take > 1 else
                      'count_confirmed')
            actions.append((slot, (status, declared)))
            counts[slot] = count
        measures.append(measure)
        cursor += take
    if lengths[0] == 0:
        original = block[0][1]
        printed = original.findall('print')
        if printed:
            at = next(i for i, take in enumerate(lengths) if take)
            measures[at] = deepcopy(measures[at])
            for mark in measures[at].findall('print'):
                measures[at].remove(mark)
            for mark in reversed(printed):
                measures[0].insert(0, deepcopy(mark))
    return measures, counts, actions


def _normalize_rest_measure(measure, state):
    """Replace empty or noisy non-pitched notes in a rest cell with one whole-bar rest."""
    if _full_rest(measure):
        return False
    inferred = _whole_rest(measure.get('number', '1'), state)
    if inferred is None:
        return False
    for old_note in list(measure.findall('note')):
        measure.remove(old_note)
    barline = measure.find("barline[@location='right']")
    at = list(measure).index(barline) if barline is not None else len(measure)
    measure.insert(at, inferred[0])
    _remove_rest_style(measure)
    return True


def calibrate_multirests_with_bar_numbers(
    pdf_path: Path,
    root: ET.Element,
    counts: dict[int, int],
    *,
    recognize: bool = False,
) -> tuple[dict[int, int], list[dict], bool]:
    """Use printed system-opening bar numbers to verify, infer, or calibrate long rests.

    Preserves *pdf_path* untouched and mutates *root* only when a measure needs
    whole-rest normalization or a leading excerpt measure number. Returns
    ``(updated_counts, bar_number_checks, mutated)``.
    """
    parts = root.findall('part')
    if len(parts) != 1 or any(t.text and t.text.strip() != '1' for t in root.findall('.//attributes/staves')):
        return dict(counts), [], False
    part = parts[0]
    measures = part.findall('measure')
    if not measures:
        return dict(counts), [], False

    from insitu.align import align_from_files

    counts = dict(counts)
    states = [(1, 4, 4)]
    cur_state = (1, 4, 4)
    for measure in measures:
        cur_state = tuple(new if new is not None else old for new, old in zip(_read_state(measure), cur_state))
        states.append(cur_state)

    stroke_only_indices: set[int] = set()
    aligned_rows: list[dict] = []
    mutated = False

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_xml = Path(tmpdir) / 'aligned.musicxml'
        tmp_xml.write_text(ET.tostring(root, encoding='unicode', xml_declaration=True), encoding='utf-8')
        try:
            layouts, ranges = align_from_files(pdf_path, tmp_xml)
        except Exception:
            return counts, [], False

    with pymupdf.open(pdf_path) as doc:
        page_cache: dict[int, tuple] = {}
        for pno, page in enumerate(doc, 1):
            staves = extract_staves(page, pno)
            if staves:
                _, heads, numbers = _page_marks(page)
                page_cache[pno] = (page, heads, numbers, page.get_drawings())

        page_line_counter: Counter[int] = Counter()
        for layout, details in zip(layouts, ranges):
            pno = layout.staff.page
            page_line_counter[pno] += 1
            line_no = page_line_counter[pno]
            printed_start = None
            if pno in page_cache:
                page, heads, numbers, drawings = page_cache[pno]
                staff = layout.staff
                printed_start = measure_numbers(page, staff)
                if details.pdf_measures > 0 and details.omr_measures == details.pdf_measures:
                    edges = [staff.x0, *staff_barlines(page, staff)]
                    if len(edges) - 1 == details.pdf_measures:
                        for slot_idx, (left, right) in enumerate(zip(edges, edges[1:])):
                            m_idx = details.omr_start + slot_idx + 1  # 1-based
                            if not (1 <= m_idx <= len(measures)):
                                continue
                            strokes = printed_rest_strokes(drawings, staff, left, right, require_caps=True)
                            if not strokes:
                                continue
                            observed_heads = any(
                                left <= x < right
                                and staff.top - 6 * staff.line_spacing <= y <= staff.bottom + 6 * staff.line_spacing
                                and 2.4 * staff.line_spacing <= size <= 4.6 * staff.line_spacing
                                for x, y, size in heads
                            )
                            if observed_heads or _pitched_cell(measures[m_idx - 1]):
                                continue
                            mark = printed_rest_info(strokes, staff, numbers)
                            if mark and mark[1] >= 2:
                                if m_idx not in counts:
                                    declared = _rest_style(measures[m_idx - 1])
                                    if recognize or declared in (None, int(mark[1])):
                                        counts[m_idx] = int(mark[1])
                                        if _normalize_rest_measure(measures[m_idx - 1], states[m_idx]):
                                            mutated = True
                            elif m_idx not in counts:
                                stroke_only_indices.add(m_idx)
            aligned_rows.append({
                'page': pno,
                'line': line_no,
                'printed_start': printed_start,
                'omr_start': details.omr_start,
                'omr_end': details.omr_end,
                'omr_measures': details.omr_measures,
                'pdf_measures': details.pdf_measures,
            })

    if not aligned_rows:
        return counts, [], mutated

    first_known = next((r['printed_start'] for r in aligned_rows if r['printed_start'] is not None), None)
    if aligned_rows[0]['printed_start'] is None and first_known is not None and first_known > 1:
        if measures[0].get('implicit') != 'yes':
            aligned_rows[0]['printed_start'] = 1

    anchors: list[tuple[int, int]] = []
    last_bar = 0
    for row_idx, row in enumerate(aligned_rows):
        val = row['printed_start']
        if isinstance(val, int) and val > last_bar:
            anchors.append((row_idx, val))
            last_bar = val

    if len(anchors) < 2:
        return counts, [], mutated

    bar_number_checks: list[dict] = []
    for (a_idx, b_start), (b_idx, b_next) in zip(anchors, anchors[1:]):
        expected_bars = b_next - b_start
        if expected_bars <= 0 or b_idx - a_idx > 3:
            continue
        span_rows = aligned_rows[a_idx:b_idx]
        if not all(
            r['pdf_measures'] > 0 and r['omr_measures'] == r['pdf_measures'] and r['omr_end'] > r['omr_start']
            for r in span_rows
        ):
            continue
        s_slot = span_rows[0]['omr_start'] + 1
        e_slot = span_rows[-1]['omr_end']
        if not (1 <= s_slot <= e_slot <= len(measures)):
            continue
        span_indices = list(range(s_slot, e_slot + 1))
        has_ending = any(measures[idx - 1].find('barline/ending') is not None for idx in span_indices)

        def _cell_span(m_idx: int) -> int:
            m_el = measures[m_idx - 1]
            if m_el.get('implicit') == 'yes':
                return 0
            c = counts.get(m_idx)
            if c is not None and c > 1:
                return c
            declared = _rest_style(m_el)
            if declared is not None and declared > 1:
                return declared
            return 1

        actual_bars = sum(_cell_span(idx) for idx in span_indices)
        status = 'verified'
        extra: dict = {}

        if actual_bars != expected_bars and not has_ending:
            stroke_targets = [idx for idx in span_indices if idx in stroke_only_indices]
            rest_targets = [idx for idx in span_indices if idx in counts and counts[idx] > 1]
            plain_rest_targets = [
                idx for idx in span_indices
                if idx not in counts
                and measures[idx - 1].get('implicit') != 'yes'
                and not _pitched_cell(measures[idx - 1])
            ]

            if len(stroke_targets) == 1:
                target = stroke_targets[0]
                inferred = expected_bars - (actual_bars - 1)
                declared = _rest_style(measures[target - 1])
                if 2 <= inferred <= 999 and (recognize or declared in (None, inferred)):
                    counts[target] = inferred
                    stroke_only_indices.discard(target)
                    if _normalize_rest_measure(measures[target - 1], states[target]):
                        mutated = True
                    actual_bars = expected_bars
                    status = 'inferred_from_bar_numbers'
                    extra = {
                        'target_measure': target,
                        'target_page': next((r['page'] for r in span_rows if r['omr_start'] < target <= r['omr_end']), span_rows[0]['page']),
                        'target_line': next((r['line'] for r in span_rows if r['omr_start'] < target <= r['omr_end']), span_rows[0]['line']),
                        'target_cell': next((target - r['omr_start'] for r in span_rows if r['omr_start'] < target <= r['omr_end']), 1),
                        'calibrated_rest_measures': inferred,
                    }
            elif not stroke_targets and len(rest_targets) == 1:
                target = rest_targets[0]
                old_val = counts[target]
                expected_count = expected_bars - (actual_bars - old_val)
                if 2 <= expected_count <= 999:
                    if recognize:
                        counts[target] = expected_count
                        if _normalize_rest_measure(measures[target - 1], states[target]):
                            mutated = True
                        actual_bars = expected_bars
                        status = 'calibrated_from_bar_numbers'
                        extra = {
                            'target_measure': target,
                            'previous_rest_measures': old_val,
                            'calibrated_rest_measures': expected_count,
                        }
                    else:
                        status = 'mismatch_review'
                        extra = {
                            'target_measure': target,
                            'previous_rest_measures': old_val,
                            'suggested_rest_measures': expected_count,
                        }
            elif (recognize and not stroke_targets and not rest_targets
                  and expected_bars > actual_bars and len(plain_rest_targets) == 1):
                target = plain_rest_targets[0]
                inferred = expected_bars - (actual_bars - 1)
                if 2 <= inferred <= 999:
                    counts[target] = inferred
                    if _normalize_rest_measure(measures[target - 1], states[target]):
                        mutated = True
                    actual_bars = expected_bars
                    status = 'inferred_from_bar_numbers'
                    extra = {
                        'target_measure': target,
                        'target_page': next((r['page'] for r in span_rows if r['omr_start'] < target <= r['omr_end']), span_rows[0]['page']),
                        'target_line': next((r['line'] for r in span_rows if r['omr_start'] < target <= r['omr_end']), span_rows[0]['line']),
                        'target_cell': next((target - r['omr_start'] for r in span_rows if r['omr_start'] < target <= r['omr_end']), 1),
                        'calibrated_rest_measures': inferred,
                    }

        if actual_bars != expected_bars and status == 'verified':
            status = 'mismatch'

        entry = {
            'page': span_rows[0]['page'],
            'line': span_rows[0]['line'],
            'start_measure': s_slot,
            'end_measure': e_slot,
            'bar_start': b_start,
            'bar_end_next': b_next,
            'expected_bars': expected_bars,
            'actual_bars': actual_bars,
            'status': status,
        }
        entry.update(extra)
        bar_number_checks.append(entry)

    return counts, bar_number_checks, mutated


def reconcile_pdf_numbered_rests_detailed(pdf_path: Path, xml_path: Path, *, recognize=False):
    """Reconcile numbered rests and run bar-number cross-checks. Never writes inputs."""
    root, counts, evidence, changed = _reconcile_pdf_numbered_rests_core(pdf_path, xml_path, recognize=recognize)
    counts, bar_checks, cal_mutated = calibrate_multirests_with_bar_numbers(
        pdf_path, root, counts, recognize=recognize
    )
    if cal_mutated:
        changed = True
    # Reflect bar-number inferences/calibrations back onto matching evidence marks
    by_target = {
        item['target_measure']: item
        for item in bar_checks
        if 'target_measure' in item and item.get('status') in (
            'inferred_from_bar_numbers', 'calibrated_from_bar_numbers'
        )
    }
    by_pos = {
        (item['target_page'], item['target_line'], item['target_cell']): item
        for item in by_target.values()
        if all(k in item for k in ('target_page', 'target_line', 'target_cell'))
    }
    if by_target:
        for mark in evidence:
            check = by_target.get(mark.get('musicxml_index'))
            if check is None:
                check = by_pos.get((mark.get('page'), mark.get('line'), mark.get('cell')))
            if check is not None:
                mark['musicxml_index'] = check['target_measure']
                mark['status'] = check['status']
                mark['calibrated_rest_measures'] = check['calibrated_rest_measures']
    return root, counts, evidence, bar_checks, changed


def reconcile_pdf_numbered_rests(pdf_path: Path, xml_path: Path, *, recognize=False):
    """Return a compact derived tree and local evidence. Never write inputs."""
    root, counts, evidence, _bar_checks, changed = reconcile_pdf_numbered_rests_detailed(
        pdf_path, xml_path, recognize=recognize
    )
    return root, counts, evidence, changed


def _reconcile_pdf_numbered_rests_core(pdf_path: Path, xml_path: Path, *, recognize=False):
    """Core per-system vector H-bar and printed digit reconciliation."""
    root = ET.fromstring(read_musicxml_bytes(xml_path))
    parts = root.findall('part')
    if len(parts) != 1 or any(t.text and t.text.strip() != '1' for t in root.findall('.//attributes/staves')):
        return root, {}, [], False
    part = parts[0]
    original = part.findall('measure')
    pages = _split(original, by_page=True)
    state = (1, 4, 4)
    states = [state]
    for measure in original:
        state = tuple(new if new is not None else old for new, old in zip(_read_state(measure), state))
        states.append(state)

    evidence, counts, result = [], {}, []
    with pymupdf.open(pdf_path) as doc:
        page_count = len(doc)
        for page_index, page in enumerate(doc):
            staves = extract_staves(page, page_index + 1)
            if not staves:
                if len(pages) == page_count:
                    result.extend(m for _, m in pages[page_index])
                continue
            _, heads, numbers = _page_marks(page)
            drawings = page.get_drawings()
            blocks = (_split([m for _, m in pages[page_index]])
                      if len(pages) == page_count else [])
            offset = pages[page_index][0][0] if blocks else 0
            reliable = len(blocks) == len(staves)
            for line, staff in enumerate(staves, 1):
                edges = [staff.x0, *staff_barlines(page, staff)]
                slots, marks = [], []
                for cell, (left, right) in enumerate(zip(edges, edges[1:]), 1):
                    strokes = printed_rest_strokes(drawings, staff, left, right, require_caps=True)
                    mark = printed_rest_info(strokes, staff, numbers)
                    observed = any(left <= x < right and staff.top - 6 * staff.line_spacing <= y
                                   <= staff.bottom + 6 * staff.line_spacing
                                   and 2.4 * staff.line_spacing <= size <= 4.6 * staff.line_spacing
                                   for x, y, size in heads)
                    slots.append((mark[1] if mark and not observed else None, observed))
                    if strokes:
                        marks.append({'page': page_index + 1, 'line': line, 'cell': cell,
                                      'bounds_points': [round(v, 2) for v in (left, staff.top, right, staff.bottom)],
                                      'printed_rest_measures': mark[1] if mark else None,
                                      'status': ('number_or_stroke_ambiguous' if mark is None else
                                                 'conflicting_noteheads' if observed else 'needs_review')})
                if marks:
                    first_printed = measure_numbers(page, staff)
                    if first_printed is not None:
                        for mark in marks:
                            mark['printed_line_start'] = first_printed
                if not reliable:
                    evidence.extend(marks)
                    continue
                block = [(offset + i, m) for i, m in blocks[line - 1]]
                known = any(count for count, _ in slots)
                prepared = (_prepare_line(block, slots, states, recognize=recognize)
                            if known and (len(block) == len(slots) or
                                          all(mark['status'] == 'needs_review' for mark in marks)) else None)
                if prepared:
                    repaired, by_slot, actions = prepared
                    counts.update({len(result) + cell: count for cell, count in by_slot.items()})
                    actions = dict(actions)
                    for mark in marks:
                        cell = mark['cell']
                        if cell in actions:
                            mark['status'], declared = actions[cell]
                            if declared:
                                mark['declared_rest_measures'] = declared
                        if cell in by_slot:
                            mark['musicxml_index'] = len(result) + cell
                            mark['musicxml_measure_number'] = repaired[cell - 1].get('number')
                    result.extend(repaired)
                else:
                    result.extend(m for _, m in block)
                evidence.extend(marks)
            if not reliable and len(pages) == page_count:
                result.extend(m for _, m in pages[page_index])
    if len(pages) != page_count or not counts:
        return root, {}, evidence, False
    changed = result != original
    if changed:
        # Replace only measure elements and retain the original sequence of
        # non-measure data in the document header.
        for measure in original:
            part.remove(measure)
        part.extend(result)
    return root, counts, evidence, changed
