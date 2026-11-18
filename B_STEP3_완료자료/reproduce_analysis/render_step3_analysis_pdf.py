"""Render the reviewed Korean analysis text and recorded-result figures."""
from pathlib import Path
import argparse
import re
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
    KeepTogether, CondPageBreak,
)

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / 'B_STEP3_완료자료'
OUTPUT = ROOT / 'output/pdf/B_STEP3_결과분석.pdf'
WIDTH = A4[0] - 34 * mm


def main():
    global FINAL, OUTPUT
    parser = argparse.ArgumentParser(description='Render the existing analysis text and figures to PDF.')
    parser.add_argument('--results-dir', type=Path, default=FINAL)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    FINAL, OUTPUT = args.results_dir, args.output
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    pdfmetrics.registerFont(TTFont('Malgun', 'C:/Windows/Fonts/malgun.ttf'))
    pdfmetrics.registerFont(TTFont('MalgunBold', 'C:/Windows/Fonts/malgunbd.ttf'))
    pdfmetrics.registerFontFamily('Malgun', normal='Malgun', bold='MalgunBold')
    ink, blue, pale = '#173247', '#126577', '#edf5f6'
    styles = {
        'title': ParagraphStyle('title', fontName='MalgunBold', fontSize=24, leading=33, textColor=colors.HexColor(ink), spaceAfter=10),
        'sub': ParagraphStyle('sub', fontName='Malgun', fontSize=9, leading=14, textColor=colors.HexColor('#586b79'), wordWrap='CJK', spaceAfter=9),
        'body': ParagraphStyle('body', fontName='Malgun', fontSize=9.2, leading=15.2, textColor=colors.HexColor('#233747'), wordWrap='CJK', spaceAfter=8),
        'h1': ParagraphStyle('h1', fontName='MalgunBold', fontSize=13.5, leading=21, textColor=colors.HexColor(blue), spaceBefore=15, spaceAfter=9, keepWithNext=True, wordWrap='CJK'),
        'cell': ParagraphStyle('cell', fontName='Malgun', fontSize=8, leading=12, wordWrap='CJK', textColor=colors.HexColor(ink)),
        'head': ParagraphStyle('head', fontName='MalgunBold', fontSize=8, leading=12, wordWrap='CJK', textColor=colors.white),
        'caption': ParagraphStyle('caption', fontName='Malgun', fontSize=8, leading=12, textColor=colors.HexColor('#586b79'), wordWrap='CJK', spaceAfter=10),
        'callout': ParagraphStyle('callout', fontName='MalgunBold', fontSize=10, leading=17, wordWrap='CJK', textColor=colors.HexColor(ink)),
    }

    def markup(text):
        text = re.sub('[\u2010-\u2015\u2212]', '-', text)
        result = escape(text)
        return re.sub(r'(https?://[^\s<]+)', r'<link href="\1" color="#126577">\1</link>', result)

    def p(text, style='body'):
        return Paragraph(markup(text), styles[style])

    def table(lines):
        rows = [[item.strip() for item in line.split('|')] for line in lines]
        n = len(rows[0])
        if any(len(row) != n for row in rows):
            raise ValueError('Inconsistent text table: ' + repr(rows[0]))
        weights = [1] * n
        if n == 8:
            weights = [0.55, 1, 1, 1.15, 1.1, 1, 1, 1.1]
        elif n == 7:
            weights = [1, .65, .7, .6, 1.3, 1.2, 1.05]
        elif n == 4:
            weights = [1.5, 1.2, 1.5, 1.45]
        colwidths = [WIDTH * w / sum(weights) for w in weights]
        data = [[p(c, 'head' if i == 0 else 'cell') for c in row] for i, row in enumerate(rows)]
        result = Table(data, colWidths=colwidths, repeatRows=1, hAlign='LEFT')
        result.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor(blue)),
            ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor(pale)]),
            ('VALIGN', (0, 0), (-1, -1), 'TOP'),
            ('LEFTPADDING', (0, 0), (-1, -1), 7), ('RIGHTPADDING', (0, 0), (-1, -1), 7),
            ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ('LINEBELOW', (0, 0), (-1, 0), .7, colors.HexColor(blue)),
            ('LINEBELOW', (0, -1), (-1, -1), .4, colors.HexColor('#c7d8de')),
        ]))
        return result

    def figure(name, caption):
        path = FINAL / 'figures' / name
        image = Image(str(path))
        image.drawHeight *= WIDTH / image.drawWidth
        image.drawWidth = WIDTH
        return KeepTogether([Spacer(1, 6), image, p(caption, 'caption')])

    text = (FINAL / 'B_STEP3_결과분석.txt').read_text(encoding='utf-8-sig')
    lines = text.splitlines()
    story = [
        Paragraph('B STEP 3<br/>결과 분석', styles['title']),
        p('정식 실행 2026-11-17 | 분석·정리 2026-11-18 | 공통 개발 규격 v1.1', 'sub'),
    ]
    box = Table([[Paragraph('8개 연구 조건 PASS · B 담당 검증 96개 PASS<br/>C·D의 S3-13 웹·API 통합은 별도 NOT_RUN', styles['callout'])]], colWidths=[WIDTH])
    box.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, -1), colors.HexColor(pale)), ('BOX', (0, 0), (-1, -1), .5, colors.HexColor('#c2dce1')), ('TOPPADDING', (0, 0), (-1, -1), 12), ('BOTTOMPADDING', (0, 0), (-1, -1), 12), ('LEFTPADDING', (0, 0), (-1, -1), 12)]))
    story.extend([box, Spacer(1, 8)])
    # Header is rendered with a compact title block above; source body starts at section 1.
    i = next(i for i, line in enumerate(lines) if line.startswith('1. '))
    charts_before = {
        '5. ': ('step3_method_comparison.png', '그림 1. 같은 Reference 정책에서 Early/Late의 방법별 결과. 점은 실제 개별 조건이며, 전체 평균은 여러 조건을 묶은 기술통계다.'),
        '6. ': ('step3_history_timeline.png', '그림 2. 같은 Step의 대응 Reference와 비교한 학습 중 Forget Gap. Step마다 Reference가 바뀌므로 곡선 양끝의 차이를 Gap Reduction으로 사용하지 않는다.'),
        '10. ': ('step3_cost_comparison.png', '그림 3. 방법 호출 시간과 순수 Replay 시간의 구분. 호출 이후 예측·평가·Reference·실행기 캐시 준비 시간은 제외된다.'),
    }
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
        is_heading = bool(re.match(r'^\d+\. ', line)) or line.startswith('부록.')
        if is_heading:
            for prefix, spec in charts_before.items():
                if line.startswith(prefix):
                    story.append(figure(*spec))
            story.extend([CondPageBreak(65), p(line, 'h1')])
            i += 1
            continue
        if '|' in line and i + 1 < len(lines) and '|' in lines[i + 1]:
            block = []
            while i < len(lines) and lines[i].strip() and '|' in lines[i]:
                block.append(lines[i].strip())
                i += 1
            if len(block) == 33 and block[0].startswith('데이터셋 | 시나리오'):
                # A short first dataset table can share the preceding page;
                # keeping a heading with one 32-row table wastes most of it.
                story.extend([table(block[:17]), Spacer(1, 12), table([block[0], *block[17:]]), Spacer(1, 9)])
            else:
                story.extend([table(block), Spacer(1, 9)])
            continue
        block = []
        while i < len(lines) and lines[i].strip():
            if re.match(r'^\d+\. ', lines[i]) or lines[i].startswith('부록.'):
                break
            block.append(lines[i].strip())
            i += 1
        if len(block) > 1 and any(s.startswith('- ') or ': ' in s for s in block):
            story.append(Paragraph('<br/>'.join(markup(s) for s in block), styles['body']))
        else:
            story.append(p(' '.join(block)))

    def page(canvas, doc):
        canvas.saveState()
        canvas.setFont('Malgun', 8)
        canvas.setFillColor(colors.HexColor('#687b88'))
        canvas.drawString(17 * mm, A4[1] - 12 * mm, 'PROJECT 6  /  B STEP 3  /  v1.1')
        canvas.setStrokeColor(colors.HexColor('#d8e3e7'))
        canvas.line(17 * mm, 15 * mm, A4[0] - 17 * mm, 15 * mm)
        canvas.drawString(17 * mm, 10 * mm, '실제 저장 결과 기반 · 2026-11-18')
        canvas.drawRightString(A4[0] - 17 * mm, 10 * mm, str(doc.page))
        canvas.restoreState()

    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=17 * mm, rightMargin=17 * mm, topMargin=22 * mm, bottomMargin=22 * mm, title='B STEP3 결과 분석 - v1.1', author='Project 6 - B', allowSplitting=True)
    doc.build(story, onFirstPage=page, onLaterPages=page)
    import shutil
    if OUTPUT.resolve() != (FINAL / OUTPUT.name).resolve():
        shutil.copy2(OUTPUT, FINAL / OUTPUT.name)
    print(str(OUTPUT))


if __name__ == '__main__':
    main()
