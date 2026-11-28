"""A printed long rest has one engraved cell and several playback bars."""
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

import pymupdf
from music21 import converter

from core.notation.jianpu import build_jianpu_ly_text
from core.omr.numbered_rests import reconcile_pdf_numbered_rests, reconcile_pdf_numbered_rests_detailed
from core.render.renderer import _expand_compact_rests_for_midi
from core.omr.homr_runner import _merge_homr_musicxml_pages
from insitu.pdf_structure import extract_staves, measure_numbers


_HEADER = """<score-partwise version="4.0"><part-list><score-part id="P1"><part-name>Flute</part-name>
</score-part></part-list><part id="P1">"""
_STATE = '<attributes><divisions>4</divisions><time><beats>5</beats><beat-type>4</beat-type></time></attributes>'
_REST = '<note><rest measure="yes"/><duration>20</duration></note>'
_PITCHED = '<note><pitch><step>C</step><octave>4</octave></pitch><duration>20</duration></note>'


def _xml(path, contents):
    path.write_text(_HEADER + contents + '</part></score-partwise>', encoding='utf-8')
    return path


def _pdf(path, *, caps=True, label='3'):
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=320)
        for y in (100, 105, 110, 115, 120):
            page.draw_line((40, y), (540, y), width=.5)
        for x in (290, 540):
            page.draw_line((x, 100), (x, 120), width=.5)
        page.draw_line((115, 110), (205, 110), width=2.5)
        if caps:
            for x in (115, 205):
                page.draw_line((x, 105), (x, 115), width=.75)
        if label:
            page.insert_text((156, 94), label, fontsize=10)
        pdf.save(path)
    return path


def _two_system_pdf(
    path,
    *,
    bar2_label='8',
    bar1_label='',
    rest_label='',
    draw_hbar=True,
    page_header='',
    bar_font='helv',
):
    """Build a 2-system vector PDF with 2 measures on system 1 and 1 measure on system 2."""
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=420)
        if page_header:
            page.insert_text((40, 28), page_header, fontsize=11, fontname=bar_font)
        # System 1 (top=100..120, line_spacing=5): 2 cells [40..290], [290..540]
        for y in (100, 105, 110, 115, 120):
            page.draw_line((40, y), (540, y), width=.5)
        for x in (290, 540):
            page.draw_line((x, 100), (x, 120), width=.5)
        if bar1_label:
            page.insert_text((42, 92), bar1_label, fontsize=8, fontname=bar_font)
        if draw_hbar:
            page.draw_line((115, 110), (205, 110), width=2.5)
            for x in (115, 205):
                page.draw_line((x, 105), (x, 115), width=.75)
        if rest_label:
            page.insert_text((156, 94), rest_label, fontsize=10)
        # System 2 (top=220..240, line_spacing=5): 1 cell [40..540]
        for y in (220, 225, 230, 235, 240):
            page.draw_line((40, y), (540, y), width=.5)
        page.draw_line((540, 220), (540, 240), width=.5)
        if bar2_label:
            page.insert_text((42, 212), bar2_label, fontsize=8, fontname=bar_font)
        pdf.save(path)
    return path


class NumberedRestTest(unittest.TestCase):
    def test_missing_rest_is_inserted_as_one_cell_with_the_current_meter(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = _pdf(root / 'input.pdf')
            xml = _xml(root / 'input.musicxml', f'<measure number="7">{_STATE}{_PITCHED}</measure>')
            before = xml.read_bytes()
            score, counts, evidence, changed = reconcile_pdf_numbered_rests(pdf, xml)
            measures = score.findall('part/measure')
            self.assertTrue(changed)
            self.assertEqual(counts, {1: 3})
            self.assertEqual(evidence[0]['status'], 'rest_inserted')
            self.assertEqual(measures[0].findtext('note/duration'), '20')
            self.assertEqual(measures[1].get('number'), '7')
            self.assertEqual(ET.tostring(measures[1].find('note')), ET.tostring(ET.fromstring(_PITCHED)))
            self.assertEqual(xml.read_bytes(), before)

            parsed = converter.parseData(ET.tostring(score, encoding='unicode'), format='musicxml')
            text = build_jianpu_ly_text(parsed, '', multirest_counts=counts)
            self.assertIn('R*3', text)
            _expand_compact_rests_for_midi(parsed, counts)
            part = parsed.parts[0]
            event = next(iter(part.recurse().notes))
            self.assertEqual(event.getOffsetInHierarchy(part), 15)

    def test_expanded_xml_stays_unchanged_on_disk_and_collapses_to_one_cell(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = _pdf(root / 'input.pdf')
            style = '<measure-style><multiple-rest>3</multiple-rest></measure-style>'
            xml = _xml(root / 'input.musicxml',
                       f'<measure number="1">{_STATE.replace("</attributes>", style + "</attributes>")}{_REST}</measure>'
                       f'<measure number="2">{_REST}</measure><measure number="3">{_REST}</measure>'
                       f'<measure number="4">{_PITCHED}</measure>')
            before = xml.read_bytes()
            text = build_jianpu_ly_text(converter.parse(xml), '')
            self.assertIn('R*3', text)
            tree, counts, evidence, changed = reconcile_pdf_numbered_rests(pdf, xml)
            self.assertTrue(changed)
            self.assertEqual(counts, {1: 3})
            self.assertEqual(evidence[0]['status'], 'expanded_rest_collapsed')
            self.assertEqual(len(tree.findall('part/measure')), 2)
            self.assertEqual(xml.read_bytes(), before)

    def test_fresh_omr_conflict_on_empty_cell_uses_source_but_user_xml_goes_to_review(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = _pdf(root / 'input.pdf', label='13')
            style = '<measure-style><multiple-rest>8</multiple-rest></measure-style>'
            xml = _xml(root / 'input.musicxml',
                       f'<measure number="1">{_STATE.replace("</attributes>", style + "</attributes>")}</measure>'
                       f'<measure number="2">{_PITCHED}</measure>')
            _, counts, report, changed = reconcile_pdf_numbered_rests(pdf, xml)
            self.assertFalse(changed)
            self.assertEqual(counts, {})
            self.assertEqual(report[0]['status'], 'count_conflict_review')
            _, counts, report, changed = reconcile_pdf_numbered_rests(pdf, xml, recognize=True)
            self.assertTrue(changed)
            self.assertEqual(counts, {1: 13})
            self.assertEqual(report[0]['status'], 'omr_count_corrected')
            self.assertEqual(report[0]['declared_rest_measures'], 8)

    def test_uncorroborated_stroke_cannot_insert_a_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            xml = _xml(root / 'input.musicxml', f'<measure number="7">{_STATE}{_PITCHED}</measure>')
            for index, (caps, label) in enumerate(((True, ''), (False, '3'))):
                with self.subTest(caps=caps):
                    pdf = _pdf(root / f'input{index}.pdf', caps=caps, label=label)
                    _, counts, _, changed = reconcile_pdf_numbered_rests(pdf, xml, recognize=True)
                    self.assertFalse(changed)
                    self.assertEqual(counts, {})

    def test_homr_page_merge_preserves_both_page_and_system_breaks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            page1 = _xml(root / 'a.musicxml', f'<measure number="1">{_STATE}{_PITCHED}</measure>')
            page2 = _xml(root / 'b.musicxml',
                         f'<measure number="1"><print new-system="yes"/>{_PITCHED}</measure>')
            combined = root / 'combined.musicxml'
            self.assertTrue(_merge_homr_musicxml_pages([page1, page2], combined))
            breaks = ET.parse(combined).findall('part/measure/print')
            self.assertEqual(breaks[0].attrib, {'new-page': 'yes', 'new-system': 'yes'})

    def test_cross_font_measure_number_ignores_high_page_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            pdf = _two_system_pdf(
                Path(tmp) / 'cross_font.pdf',
                bar1_label='',
                bar2_label='9',
                page_header='12',
                bar_font='helv',
            )
            with pymupdf.open(pdf) as doc:
                staves = extract_staves(doc[0], 1)
                self.assertEqual(len(staves), 2)
                self.assertIsNone(measure_numbers(doc[0], staves[0]))
                self.assertEqual(measure_numbers(doc[0], staves[1]), 9)

    def test_bar_numbers_infer_unlabelled_capped_rest_stroke(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = _two_system_pdf(root / 'unlabelled.pdf', bar2_label='8', rest_label='', draw_hbar=True)
            xml = _xml(
                root / 'input.musicxml',
                f'<measure number="1">{_STATE}{_REST}</measure>'
                f'<measure number="2">{_PITCHED}</measure>'
                f'<measure number="3"><print new-system="yes"/>{_PITCHED}</measure>',
            )
            tree, counts, _ev, checks, _changed = reconcile_pdf_numbered_rests_detailed(pdf, xml, recognize=True)
            self.assertEqual(counts, {1: 6})
            self.assertEqual(len(checks), 1)
            self.assertEqual(checks[0]['status'], 'inferred_from_bar_numbers')
            self.assertEqual(checks[0]['calibrated_rest_measures'], 6)

            parsed = converter.parseData(ET.tostring(tree, encoding='unicode'), format='musicxml')
            text = build_jianpu_ly_text(parsed, '', multirest_counts=counts)
            self.assertIn('R*6', text)

    def test_bar_numbers_calibrate_misread_rest_in_recognize_mode_and_protect_user_mxl(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # System 1 prints misread '2' on the H-bar rest + 1 pitched bar; system 2 prints bar '9' -> true rest is 7.
            pdf = _two_system_pdf(root / 'misread.pdf', bar2_label='9', rest_label='2', draw_hbar=True)
            xml = _xml(
                root / 'input.musicxml',
                f'<measure number="1">{_STATE}{_REST}</measure>'
                f'<measure number="2">{_PITCHED}</measure>'
                f'<measure number="3"><print new-system="yes"/>{_PITCHED}</measure>',
            )
            # User-supplied XML (recognize=False): keep PDF digit 2 and report mismatch_review with suggestion 7.
            _, counts_user, _, checks_user, _ = reconcile_pdf_numbered_rests_detailed(pdf, xml, recognize=False)
            self.assertEqual(counts_user, {1: 2})
            self.assertEqual(checks_user[0]['status'], 'mismatch_review')
            self.assertEqual(checks_user[0]['suggested_rest_measures'], 7)

            # Fresh OMR (recognize=True): calibrate 2 -> 7 from bar numbers.
            _, counts_omr, _, checks_omr, _ = reconcile_pdf_numbered_rests_detailed(pdf, xml, recognize=True)
            self.assertEqual(counts_omr, {1: 7})
            self.assertEqual(checks_omr[0]['status'], 'calibrated_from_bar_numbers')
            self.assertEqual(checks_omr[0]['previous_rest_measures'], 2)
            self.assertEqual(checks_omr[0]['calibrated_rest_measures'], 7)

    def test_bar_numbers_infer_missed_plain_rest_and_skip_volta_endings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = _two_system_pdf(root / 'plain.pdf', bar2_label='6', rest_label='', draw_hbar=False)
            xml = _xml(
                root / 'plain.musicxml',
                f'<measure number="1">{_STATE}{_REST}</measure>'
                f'<measure number="2">{_PITCHED}</measure>'
                f'<measure number="3"><print new-system="yes"/>{_PITCHED}</measure>',
            )
            _, counts, _, checks, _ = reconcile_pdf_numbered_rests_detailed(pdf, xml, recognize=True)
            self.assertEqual(counts, {1: 4})
            self.assertEqual(checks[0]['status'], 'inferred_from_bar_numbers')

            xml_volta = _xml(
                root / 'volta.musicxml',
                f'<measure number="1">{_STATE}{_REST}</measure>'
                f'<measure number="2">{_PITCHED}<barline location="right">'
                f'<ending number="1" type="stop"/></barline></measure>'
                f'<measure number="3"><print new-system="yes"/>{_PITCHED}</measure>',
            )
            _, counts_v, _, checks_v, _ = reconcile_pdf_numbered_rests_detailed(pdf, xml_volta, recognize=True)
            self.assertEqual(counts_v, {})
            self.assertEqual(checks_v[0]['status'], 'mismatch')

    def test_recognize_overrides_hallucinated_pitch_on_vector_hbar_rest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = _pdf(root / 'hallucinated.pdf', caps=True, label='7')
            # Homr mistakenly emits a pitched note inside the H-bar rest cell
            xml = _xml(
                root / 'input.musicxml',
                f'<measure number="1">{_STATE}{_PITCHED}</measure>'
                f'<measure number="2">{_PITCHED}</measure>',
            )
            # Explicit user XML (recognize=False) is NOT overwritten
            _, counts_u, _, changed_u = reconcile_pdf_numbered_rests(pdf, xml, recognize=False)
            self.assertEqual(counts_u, {})
            self.assertFalse(changed_u)
            # Fresh OMR (recognize=True) trusts vector H-bar + digit + 0 noteheads
            tree, counts_o, _, changed_o = reconcile_pdf_numbered_rests(pdf, xml, recognize=True)
            self.assertEqual(counts_o, {1: 7})
            self.assertTrue(changed_o)
            self.assertIsNone(tree.findall('part/measure')[0].find('note/pitch'))

    def test_recognize_collapses_pure_rest_system_with_split_omr_cells(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdf = root / 'all_rest.pdf'
            with pymupdf.open() as doc:
                page = doc.new_page(width=600, height=320)
                for y in (100, 105, 110, 115, 120):
                    page.draw_line((40, y), (540, y), width=.5)
                for x in (290, 540):
                    page.draw_line((x, 100), (x, 120), width=.5)
                # Cell 1: 2-bar H-bar rest; Cell 2: 10-bar H-bar rest
                for x0, x1, txt in ((115, 205, '2'), (365, 455, '10')):
                    page.draw_line((x0, 110), (x1, 110), width=2.5)
                    page.draw_line((x0, 105), (x0, 115), width=.75)
                    page.draw_line((x1, 105), (x1, 115), width=.75)
                    page.insert_text(((x0 + x1) / 2 - 4, 94), txt, fontsize=10)
                doc.save(pdf)
            # Homr emits 3 pure-rest measures for 2 PDF long-rest cells
            xml = _xml(
                root / 'split.musicxml',
                f'<measure number="1">{_STATE}{_REST}</measure>'
                f'<measure number="2">{_REST}</measure>'
                f'<measure number="3">{_REST}</measure>',
            )
            tree, counts, _, changed = reconcile_pdf_numbered_rests(pdf, xml, recognize=True)
            self.assertTrue(changed)
            self.assertEqual(counts, {1: 2, 2: 10})
            self.assertEqual(len(tree.findall('part/measure')), 2)


if __name__ == '__main__':
    unittest.main()
