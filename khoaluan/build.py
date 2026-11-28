"""Ghép khóa luận vào mẫu Word của khoa (mẫu KHMT, logo mới từ mẫu KTPM)."""
import copy, re, unicodedata, sys
from pathlib import Path
import docx
from docx.shared import Pt, Cm, Emu, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT, WD_BREAK
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from lxml import etree

W = Path(__file__).parent
SRC = W / 'src'
DIR_U = Path('/mnt/user-data/uploads/fall-detection-tinyml/figures')
DIR_G = W / 'fig'
OUT = W / 'Khoa_luan_TinyML_Fall_Detection.docx'
TEXT_W = 15.5  # cm

# ------------------------------------------------------------------ đọc nguồn
CHAPTERS = [['ch1.md'], ['ch2.md'], ['ch3.md'], ['ch4a.md', 'ch4b.md'], ['ch5.md']]
chap_lines = [sum((open(SRC / f, encoding='utf-8').read().splitlines() for f in fs), [])
              for fs in CHAPTERS]
app_lines = open(SRC / 'appendix.md', encoding='utf-8').read().splitlines()

refs = {}
for line in open(SRC / 'refs.txt', encoding='utf-8'):
    if '|' in line:
        k, v = line.rstrip('\n').split('|', 1)
        refs[k] = v

front = {}
cur = None
for line in open(SRC / 'front.md', encoding='utf-8').read().splitlines():
    if line.startswith('@@'):
        cur = line[2:].strip(); front[cur] = []
    elif line.strip():
        front[cur].append(line)

# ------------------------------------------------------------------ đánh số
labels = {}
cited = []
LAB = re.compile(r'\{#([a-z]+:[A-Za-z0-9_]+)\}')


def strip_label(s):
    m = LAB.search(s)
    return (LAB.sub('', s).rstrip(), m.group(1) if m else None)


for ci, lines in enumerate(chap_lines, 1):
    h2 = h3 = nf = nt = ne = 0
    for ln in lines:
        if ln.startswith('### '):
            h3 += 1; _, lab = strip_label(ln)
            if lab: labels[lab] = f'mục {ci}.{h2}.{h3}'
        elif ln.startswith('## '):
            h2 += 1; h3 = 0; _, lab = strip_label(ln)
            if lab: labels[lab] = f'mục {ci}.{h2}'
        elif ln.startswith('!fig'):
            nf += 1; _, lab = strip_label(ln)
            if lab: labels[lab] = f'Hình {ci}.{nf}'
        elif ln.startswith('@table'):
            nt += 1; _, lab = strip_label(ln)
            if lab: labels[lab] = f'Bảng {ci}.{nt}'
        elif ln.startswith('=EQ'):
            ne += 1; _, lab = strip_label(ln)
            if lab: labels[lab] = f'({ci}.{ne})'
        for k in re.findall(r'\{ref:([a-z0-9]+)\}', ln):
            if k not in refs: sys.exit('Thiếu tài liệu: ' + k)
            if k not in cited: cited.append(k)
na = 0
for ln in app_lines:
    if ln.startswith('#P'):
        letter = ln.split()[2][0]; na = 0
    if ln.startswith('@table'):
        na += 1; _, lab = strip_label(ln)
        if lab: labels[lab] = f'Bảng {letter}.{na}'


def sort_key(s):
    s = unicodedata.normalize('NFD', s)
    return ''.join(c for c in s if unicodedata.category(c) != 'Mn').lower()


ref_order = sorted(cited, key=lambda k: sort_key(refs[k]))
ref_num = {k: i + 1 for i, k in enumerate(ref_order)}


def resolve(s):
    def refgroup(m):
        keys = re.findall(r'ref:([a-z0-9]+)', m.group(0))
        return ', '.join(f'[{ref_num[k]}]' for k in keys)
    s = re.sub(r'(\{ref:[a-z0-9]+\})+', refgroup, s)

    def lab(m):
        k = m.group(1)
        if k not in labels: sys.exit('Thiếu nhãn: ' + k)
        return labels[k]
    s = re.sub(r'\{((?:fig|tab|eq|sec):[A-Za-z0-9_]+)\}', lab, s)
    return s


# ------------------------------------------------------------------ mẫu
doc = docx.Document(str(W / 'mau_khmt.docx'))
body = doc.element.body
els = list(body.iterchildren())
styles = doc.styles

# Caption theo hướng dẫn của mẫu: TNR 13, trước 6 pt, sau 12 pt, 1,15 dòng, canh giữa
cap = styles['Caption']
cap.font.size = Pt(13); cap.font.italic = False; cap.font.color.rgb = RGBColor(0, 0, 0)
cap.paragraph_format.space_before = Pt(6); cap.paragraph_format.space_after = Pt(12)
cap.paragraph_format.line_spacing = 1.15
cap.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
cap.paragraph_format.first_line_indent = Cm(0)

# Gạch đầu dòng: dấu • phông Times New Roman
num = doc.part.numbering_part.element
for an in num.findall(qn('w:abstractNum')):
    if an.get(qn('w:abstractNumId')) == '1':
        lvl = an.find(qn('w:lvl'))
        lvl.find(qn('w:lvlText')).set(qn('w:val'), '•')
        rpr = lvl.find(qn('w:rPr'))
        if rpr is not None:
            f = rpr.find(qn('w:rFonts'))
            if f is not None:
                for a in ('ascii', 'hAnsi', 'eastAsia', 'cs'):
                    f.set(qn('w:' + a), 'Times New Roman')
        ind = lvl.find(qn('w:pPr')).find(qn('w:ind'))
        ind.set(qn('w:left'), '567'); ind.set(qn('w:hanging'), '283')


# ------------------------------------------------------------------ tiện ích
def set_text(p_el, text):
    """Đặt lại chữ của một đoạn, giữ định dạng run đầu tiên."""
    runs = p_el.findall(qn('w:r'))
    first = None
    for r in runs:
        if r.find(qn('w:t')) is not None and first is None:
            first = r
        else:
            if r.find(qn('w:drawing')) is None:
                p_el.remove(r)
    for t in first.findall(qn('w:t'))[1:]:
        first.remove(t)
    t = first.find(qn('w:t')); t.text = text
    t.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve')


def new_par(style=None):
    p = doc.add_paragraph()
    if style: p.style = styles[style]
    return p


def move_before(anchor, el):
    anchor.addprevious(el)


TOK = re.compile(r'(\*\*[^*]+?\*\*|\*[^*\s][^*]*?\*|`[^`]+?`|~[^~]+?~|\^[^^]+?\^)')


def add_inline(p, text, bold=False, italic=False, size=None):
    text = resolve(text)
    for part in TOK.split(text):
        if not part: continue
        b, i, sub, sup, mono = bold, italic, False, False, False
        if part.startswith('**') and part.endswith('**') and len(part) > 4:
            part = part[2:-2]; b = True
        elif part.startswith('`') and part.endswith('`'):
            part = part[1:-1]; mono = True
        elif part.startswith('~') and part.endswith('~') and len(part) > 2:
            part = part[1:-1]; sub = True
        elif part.startswith('^') and part.endswith('^') and len(part) > 2:
            part = part[1:-1]; sup = True
        elif part.startswith('*') and part.endswith('*') and len(part) > 2:
            part = part[1:-1]; i = True
        r = p.add_run(part)
        r.bold = b or None; r.italic = i or None
        if sub: r.font.subscript = True
        if sup: r.font.superscript = True
        if mono: r.font.name = 'Courier New'; r.font.size = Pt(11)
        if size and not mono: r.font.size = Pt(size)


def add_field(p, instr, result, bold=False):
    def run_with(tag, **attrs):
        r = OxmlElement('w:r')
        if bold:
            rpr = OxmlElement('w:rPr'); rpr.append(OxmlElement('w:b')); r.append(rpr)
        e = OxmlElement(tag)
        for k, v in attrs.items(): e.set(qn(k), v)
        r.append(e); return r, e
    r, _ = run_with('w:fldChar', **{'w:fldCharType': 'begin'}); p._p.append(r)
    r, e = run_with('w:instrText'); e.text = ' ' + instr + ' '
    e.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); p._p.append(r)
    r, _ = run_with('w:fldChar', **{'w:fldCharType': 'separate'}); p._p.append(r)
    r, e = run_with('w:t'); e.text = result
    e.set('{http://www.w3.org/XML/1998/namespace}space', 'preserve'); p._p.append(r)
    r, _ = run_with('w:fldChar', **{'w:fldCharType': 'end'}); p._p.append(r)


def caption(kind, chap, n, text, appendix_letter=None):
    p = new_par('Caption')
    if appendix_letter:
        p.add_run(f'{kind} {appendix_letter}.{n}: ')
    else:
        p.add_run(f'{kind} {chap}.')
        add_field(p, f'SEQ {kind} \\r {n} \\* ARABIC', str(n))   # \r: số cố định, Word và LibreOffice hiển thị giống nhau
        p.add_run(': ')
    add_inline(p, text)
    return p


def set_cell_borders(tbl):
    tblPr = tbl._tbl.tblPr
    b = OxmlElement('w:tblBorders')
    for side in ('top', 'left', 'bottom', 'right', 'insideH', 'insideV'):
        e = OxmlElement('w:' + side)
        e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '4'); e.set(qn('w:space'), '0')
        e.set(qn('w:color'), '000000'); b.append(e)
    tblPr.append(b)


NUMRE = re.compile(r'^[\s\d.,%×≈~+−\-–()/µsKBlầnđiểm*]+$')


def make_table(rows):
    ncol = max(len(r) for r in rows)
    rows = [r + [''] * (ncol - len(r)) for r in rows]
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_cell_borders(t)
    lens = []
    for c in range(ncol):
        L = [len(resolve(r[c]).replace('**', '')) for r in rows]
        lens.append(min(max(max(L), 5), 48) + 3)
    tot = sum(lens)
    widths = [TEXT_W * l / tot for l in lens]
    tblPr = t._tbl.tblPr
    tw = OxmlElement('w:tblW'); tw.set(qn('w:w'), str(int(TEXT_W * 567))); tw.set(qn('w:type'), 'dxa')
    for old in tblPr.findall(qn('w:tblW')): tblPr.remove(old)
    tblPr.append(tw)
    lay = OxmlElement('w:tblLayout'); lay.set(qn('w:type'), 'fixed'); tblPr.append(lay)
    grid = t._tbl.tblGrid
    for gc, w in zip(grid.findall(qn('w:gridCol')), widths):
        gc.set(qn('w:w'), str(int(w * 567)))
    small = 11 if ncol <= 4 else 10
    for ri, r in enumerate(rows):
        row = t.rows[ri]
        if ri == 0:
            trPr = row._tr.get_or_add_trPr(); h = OxmlElement('w:tblHeader'); trPr.append(h)
        cs = OxmlElement('w:cantSplit'); row._tr.get_or_add_trPr().append(cs)
        for ci, txt in enumerate(r):
            cell = row.cells[ci]
            cell.width = Cm(widths[ci])
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.first_line_indent = Cm(0); pf.space_before = Pt(2); pf.space_after = Pt(2)
            pf.line_spacing = 1.1
            plain = resolve(txt).replace('**', '').strip()
            pf.alignment = (WD_ALIGN_PARAGRAPH.CENTER if (ri == 0 or (ci > 0 and NUMRE.match(plain)))
                            else WD_ALIGN_PARAGRAPH.LEFT)
            add_inline(p, txt.strip(), bold=(ri == 0), size=small)
            if ri == 0:
                tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement('w:shd')
                sh.set(qn('w:val'), 'clear'); sh.set(qn('w:color'), 'auto'); sh.set(qn('w:fill'), 'E7E6E6')
                tcPr.append(sh)
    return t


def set_num(p, lvl, numid='2'):
    pPr = p._p.get_or_add_pPr(); npr = OxmlElement('w:numPr')
    il = OxmlElement('w:ilvl'); il.set(qn('w:val'), str(lvl))
    nid = OxmlElement('w:numId'); nid.set(qn('w:val'), numid)
    npr.append(il); npr.append(nid)
    ps = pPr.find(qn('w:pStyle'))
    (ps.addnext(npr) if ps is not None else pPr.insert(0, npr))


def emit_block(lines, anchor, chap=None, appendix=False):
    nf = nt = ne = 0
    letter = None
    i = 0
    out = []

    def put(el):
        move_before(anchor, el)

    while i < len(lines):
        ln = lines[i]
        s = ln.strip()
        if not s:
            i += 1; continue
        if s.startswith('#P '):
            title = s[3:].strip(); letter = title.split()[2][0]; nt = 0
            p = new_par('Content'); p.paragraph_format.page_break_before = (letter != 'A')
            p.paragraph_format.keep_with_next = True
            p.paragraph_format.first_line_indent = Cm(0)
            add_inline(p, title, bold=True)
            pPr = p._p.get_or_add_pPr(); ol = OxmlElement('w:outlineLvl'); ol.set(qn('w:val'), '1'); pPr.append(ol)
            put(p._p)
        elif s.startswith('# '):
            p = new_par('Heading 1'); p.paragraph_format.page_break_before = True
            set_num(p, 0); add_inline(p, strip_label(s[2:])[0].upper()); put(p._p)
        elif s.startswith('### '):
            p = new_par('Heading 3'); set_num(p, 2); add_inline(p, strip_label(s[4:])[0]); put(p._p)
        elif s.startswith('## '):
            p = new_par('Heading 2'); set_num(p, 1); add_inline(p, strip_label(s[3:])[0]); put(p._p)
        elif s.startswith('- '):
            p = new_par('Bullet')
            pPr = p._p.get_or_add_pPr(); npr = OxmlElement('w:numPr')
            il = OxmlElement('w:ilvl'); il.set(qn('w:val'), '0'); nid = OxmlElement('w:numId'); nid.set(qn('w:val'), '1')
            npr.append(il); npr.append(nid); pPr.insert(1, npr)
            p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            add_inline(p, s[2:]); put(p._p)
        elif s.startswith('!fig'):
            nf += 1
            body_, lab = strip_label(s[4:])
            path, cap_, width = [x.strip() for x in body_.split('|')]
            path = (DIR_U if path.startswith('U:') else DIR_G) / path[2:]
            p = new_par('Hinh'); p.paragraph_format.keep_with_next = True
            p.paragraph_format.first_line_indent = Cm(0)
            p.add_run().add_picture(str(path), width=Cm(min(float(width), TEXT_W)))
            put(p._p)
            put(caption('Hình', chap, nf, cap_)._p)
        elif s.startswith('@table'):
            nt += 1
            cap_, lab = strip_label(s[6:].strip())
            c = caption('Bảng', chap, nt, cap_, appendix_letter=letter if appendix else None)
            c.paragraph_format.keep_with_next = True
            c.paragraph_format.space_before = Pt(10); c.paragraph_format.space_after = Pt(6)
            put(c._p)
            rows = []
            i += 1
            while i < len(lines) and lines[i].strip().startswith('|'):
                cells = [x for x in lines[i].strip().strip('|').split('|')]
                rows.append(cells); i += 1
            t = make_table(rows); put(t._tbl)
            if i < len(lines) and lines[i].strip().startswith('@note'):
                p = new_par('Content'); p.paragraph_format.space_before = Pt(4)
                p.paragraph_format.first_line_indent = Cm(0)
                add_inline(p, lines[i].strip()[5:].strip(), italic=True, size=11); put(p._p)
                i += 1
            continue
        elif s.startswith('=EQ'):
            ne += 1
            f, lab = strip_label(s[3:].strip())
            p = new_par('Content'); p.paragraph_format.first_line_indent = Cm(0)
            ts = p.paragraph_format.tab_stops
            ts.add_tab_stop(Cm(TEXT_W / 2), WD_TAB_ALIGNMENT.CENTER)
            ts.add_tab_stop(Cm(TEXT_W - 0.05), WD_TAB_ALIGNMENT.RIGHT)
            p.add_run('\t'); add_inline(p, f); p.add_run(f'\t({chap}.{ne})')
            put(p._p)
        elif s.startswith('> '):
            p = new_par('Content'); p.paragraph_format.first_line_indent = Cm(0)
            pPr = p._p.get_or_add_pPr(); bd = OxmlElement('w:pBdr')
            for side in ('top', 'left', 'bottom', 'right'):
                e = OxmlElement('w:' + side); e.set(qn('w:val'), 'single'); e.set(qn('w:sz'), '6')
                e.set(qn('w:space'), '4'); e.set(qn('w:color'), 'C00000'); bd.append(e)
            pPr.append(bd)
            sh = OxmlElement('w:shd'); sh.set(qn('w:val'), 'clear'); sh.set(qn('w:fill'), 'FFF2CC'); pPr.append(sh)
            add_inline(p, s[2:]); put(p._p)
        else:
            p = new_par('Content'); add_inline(p, s); put(p._p)
        i += 1


# ------------------------------------------------------------------ bìa
TITLE_VN = ('PHÁT HIỆN TÉ NGÃ TRÊN THIẾT BỊ ĐEO NGƯỜI BẰNG MÔ HÌNH TINYML TỐI ƯU: '
            'KHẢO SÁT ĐÁNH ĐỔI TÀI NGUYÊN VÀ CHIẾN LƯỢC SUY LUẬN PHÂN TẦNG TRÊN ESP32-S3')
TITLE_EN = ('FALL DETECTION ON WEARABLE DEVICES WITH OPTIMIZED TINYML MODELS: '
            'A STUDY OF RESOURCE TRADE-OFFS AND CASCADED INFERENCE ON ESP32-S3')
DATE_VN = 'THÀNH PHỐ HỒ CHÍ MINH, THÁNG 12 NĂM 2026'
for base in (0, 23):
    set_text(els[base + 8], 'NGUYỄN TẤN ANH')
    set_text(els[base + 9], 'BÙI NGUYỄN MAI BON')
set_text(els[11], TITLE_VN); set_text(els[35], TITLE_VN)
set_text(els[14], 'Ngành: Khoa học máy tính'); set_text(els[37], 'Ngành: Khoa học máy tính')
set_text(els[17], 'Giảng viên hướng dẫn: ThS. Võ Quang Hoàng Khang')
set_text(els[40], 'Giảng viên hướng dẫn: ThS. Võ Quang Hoàng Khang')
set_text(els[20], DATE_VN); set_text(els[43], DATE_VN)
set_text(els[51], 'NGUYEN TAN ANH'); set_text(els[52], 'BUI NGUYEN MAI BON')
set_text(els[54], TITLE_EN)
set_text(els[55], 'Major: Computer Science')
set_text(els[61], 'Supervisor: M.Sc. Vo Quang Hoang Khang')
set_text(els[66], 'HO CHI MINH CITY – 2026')

def is_blank(e):
    return (e.tag == qn('w:p') and not ''.join(t.text or '' for t in e.iter(qn('w:t'))).strip()
            and e.find('.//' + qn('w:drawing')) is None and e.find('.//' + qn('w:sectPr')) is None
            and e.find('.//' + qn('w:br')) is None)
for lo, hi in ((7, 20), (30, 43), (50, 66)):
    for i in range(lo, hi):
        if is_blank(els[i]) and is_blank(els[i + 1]) and els[i].getparent() is not None:
            body.remove(els[i])

for i in range(33, 43):
    if is_blank(els[i]) and els[i].getparent() is not None:
        body.remove(els[i])
docx.text.paragraph.Paragraph(els[46], doc).paragraph_format.page_break_before = True

# logo mới
logo = open(W / 'u_ktpm/word/media/image1.png', 'rb').read()
ratio = 148 / 245
for rid in ('rId9', 'rId11'):
    doc.part.related_parts[rid]._blob = logo
for el in els[:67]:
    for blip in el.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}blip'):
        if blip.get(qn('r:embed')) in ('rId9', 'rId11'):
            node = blip
            while node is not None and node.tag not in (qn('wp:inline'), qn('wp:anchor')):
                node = node.getparent()
            ext = node.find(qn('wp:extent'))
            cx = int(ext.get('cx')); cy = int(cx * ratio)
            ext.set('cy', str(cy))
            for aext in node.iter('{http://schemas.openxmlformats.org/drawingml/2006/main}ext'):
                if aext.get('cx'): aext.set('cx', str(cx)); aext.set('cy', str(cy))

# ------------------------------------------------------------------ abstract
set_text(els[68], TITLE_EN)
for e in els[70:78]: body.remove(e)
for para in front['ABSTRACT']:
    p = new_par('Content'); add_inline(p, para); move_before(els[79], p._p)
set_text(els[79], front['KEYWORDS'][0])
# bỏ đoạn trống + ngắt trang sau Keywords (dễ tràn sinh trang trắng); dùng page_break_before cho tiêu đề kế tiếp
_nx = els[79].getnext()
while _nx is not None and _nx.tag == qn('w:p') and not ''.join(_nx.itertext()).strip():
    _nn = _nx.getnext(); _nx.getparent().remove(_nx); _nx = _nn
docx.text.paragraph.Paragraph(_nx, doc).paragraph_format.page_break_before = True

# lời cảm ơn
for para in front['CAMON']:
    p = new_par('Content'); add_inline(p, para); move_before(els[83], p._p)
for e in [els[83]] + els[84:94]: body.remove(e)
set_text(els[97], 'Nhóm sinh viên thực hiện')
_pf = docx.text.paragraph.Paragraph(els[97], doc).paragraph_format
_pf.left_indent = Cm(0); _pf.first_line_indent = Cm(0); _pf.alignment = WD_ALIGN_PARAGRAPH.RIGHT

# mục lục, danh mục hình
def reset_toc(sdt, instr, msg):
    content = sdt.find(qn('w:sdtContent'))
    for ch in list(content): content.remove(ch)
    p = new_par('Content'); add_field(p, instr, msg); content.append(p._p)


reset_toc(els[172], 'TOC \\o "1-3" \\h \\z \\u', 'Nhấn chuột phải, chọn Update Field để cập nhật mục lục.')
set_text(els[173], 'DANH MỤC HÌNH ẢNH')
for br in els[173].iter(qn('w:br')): br.getparent().remove(br)
docx.text.paragraph.Paragraph(els[173], doc).paragraph_format.page_break_before = True
reset_toc(els[174], 'TOC \\h \\z \\c "Hình"', 'Nhấn chuột phải, chọn Update Field để cập nhật danh mục hình.')
# danh mục bảng
p = new_par('Heading 1N'); p.paragraph_format.page_break_before = True; p.add_run('DANH MỤC BẢNG BIỂU')
move_before(els[175], p._p)
p = new_par('Content'); add_field(p, 'TOC \\h \\z \\c "Bảng"', 'Nhấn chuột phải, chọn Update Field để cập nhật danh mục bảng.')
move_before(els[175], p._p)

# danh mục viết tắt
tbl = els[177]
trs = tbl.findall(qn('w:tr'))
tpl_row = trs[1]
for tr in trs[1:]: tbl.remove(tr)
for line in front['VIETTAT']:
    a, b, c = line.split('|')
    tr = copy.deepcopy(tpl_row)
    for tc, txt in zip(tr.findall(qn('w:tc')), (a, b, c)):
        ps = tc.findall(qn('w:p'))
        for extra in ps[1:]: tc.remove(extra)
        p0 = ps[0]
        rs = p0.findall(qn('w:r'))
        if rs:
            set_text(p0, txt)
        else:
            r = OxmlElement('w:r'); t = OxmlElement('w:t'); t.text = txt; r.append(t); p0.append(r)
    tbl.append(tr)
grid = tbl.find(qn('w:tblGrid'))
for gc, w in zip(grid.findall(qn('w:gridCol')), (2.6, 6.2, 6.7)):
    gc.set(qn('w:w'), str(int(w * 567)))
for tr in tbl.findall(qn('w:tr')):
    for tc, w in zip(tr.findall(qn('w:tc')), (2.6, 6.2, 6.7)):
        tcw = tc.find(qn('w:tcPr')).find(qn('w:tcW'))
        if tcw is not None: tcw.set(qn('w:w'), str(int(w * 567))); tcw.set(qn('w:type'), 'dxa')
        for pe in tc.findall(qn('w:p')):
            _para = docx.text.paragraph.Paragraph(pe, doc)
            pp = _para.paragraph_format
            pp.space_before = Pt(0); pp.space_after = Pt(0); pp.line_spacing = 1.0
            for _r in _para.runs: _r.font.size = Pt(12)   # bảng viết tắt gọn trong một trang
# bỏ các đoạn trống ngay sau bảng viết tắt (tránh đẩy sang một trang trắng)
_nx = tbl.getnext()
while _nx is not None and _nx.tag == qn('w:p') and not ''.join(_nx.itertext()).strip() \
        and _nx.find('.//' + qn('w:sectPr')) is None and _nx.find('.//' + qn('w:br')) is None:
    _nn = _nx.getnext(); _nx.getparent().remove(_nx); _nx = _nn

# tóm tắt tiếng Việt
p = new_par('Heading 1N'); p.paragraph_format.page_break_before = True; p.add_run('TÓM TẮT')
move_before(els[180], p._p)
p = new_par('Content'); p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.first_line_indent = Cm(0); add_inline(p, TITLE_VN, bold=True)
move_before(els[180], p._p)
for para in front['TOMTAT']:
    p = new_par('Content'); add_inline(p, para); move_before(els[180], p._p)
p = new_par('Content'); add_inline(p, front['TUKHOA'][0], bold=True); move_before(els[180], p._p)
# đoạn ngắt phần ngay sau Từ khóa (cỡ 16pt + tab) dễ tràn sang trang trắng: thu nhỏ tối đa
_sp = p._p.getnext()
if _sp is not None and _sp.find('.//' + qn('w:sectPr')) is not None:
    for _r in _sp.findall(qn('w:r')):
        _sp.remove(_r)
    _ppr = _sp.find(qn('w:pPr'))
    for _old in _ppr.findall(qn('w:spacing')):
        _ppr.remove(_old)
    _spc = OxmlElement('w:spacing'); _spc.set(qn('w:before'), '0'); _spc.set(qn('w:after'), '0')
    _spc.set(qn('w:line'), '20'); _spc.set(qn('w:lineRule'), 'exact')
    _ppr.insert(0, _spc)
    _rpr = _ppr.find(qn('w:rPr'))
    if _rpr is not None:
        for _t in ('w:sz', 'w:szCs'):
            for _e in _rpr.findall(qn(_t)):
                _e.set(qn('w:val'), '2')

# ------------------------------------------------------------------ nội dung chính
anchor_main = els[375]
for e in els[181:375]: body.remove(e)
for ci, lines in enumerate(chap_lines, 1):
    emit_block(lines, anchor_main, chap=ci)

# tài liệu tham khảo
p = new_par('Heading 1N'); p.paragraph_format.page_break_before = True; p.add_run('TÀI LIỆU THAM KHẢO')
move_before(anchor_main, p._p)
p = new_par('Content'); add_inline(p, '**Tiếng Anh**'); move_before(anchor_main, p._p)
for k in ref_order:
    p = new_par('Content')
    pf = p.paragraph_format
    pf.left_indent = Cm(1); pf.first_line_indent = Cm(-1); pf.space_before = Pt(4)
    pf.alignment = WD_ALIGN_PARAGRAPH.LEFT
    add_inline(p, f'[{ref_num[k]}]. ' + refs[k])
    move_before(anchor_main, p._p)

# ------------------------------------------------------------------ phụ lục
p = new_par('Heading 1N'); p.add_run('PHỤ LỤC')
move_before(els[376], p._p)
for e in els[376:381]: body.remove(e)
emit_block(app_lines, els[381], appendix=True)

# nhật ký
set_text(els[383], 'Đề tài: Phát hiện té ngã trên thiết bị đeo người bằng mô hình TinyML tối ưu: '
                   'khảo sát đánh đổi tài nguyên và chiến lược suy luận phân tầng trên ESP32-S3')
set_text(els[384], 'Giảng viên hướng dẫn: ThS. Võ Quang Hoàng Khang')

# header, footer
for sec in doc.sections:
    for part in (sec.header, sec.footer):
        if part.is_linked_to_previous: continue
        for p in part.paragraphs:
            for r in p.runs:
                if 'Hướng dẫn và mẫu báo cáo' in r.text:
                    r.text = 'Khóa luận tốt nghiệp ngành Khoa học máy tính'
                if 'Tên sinh viên 1' in r.text:
                    r.text = 'Nguyễn Tấn Anh – Bùi Nguyễn Mai Bon'
                    r._r.append(OxmlElement('w:tab'))   # đẩy số trang sang lề phải
                    for t in p._p.iter(qn('w:tab')):
                        if t.get(qn('w:val')) == 'right': t.set(qn('w:pos'), '8789')

# Word tự cập nhật mục lục, danh mục khi mở
st = doc.settings.element
uf = OxmlElement('w:updateFields'); uf.set(qn('w:val'), 'true'); st.append(uf)

# thuộc tính tài liệu
cp = doc.core_properties
cp.title = 'Khóa luận tốt nghiệp: Phát hiện té ngã bằng TinyML trên ESP32-S3'
cp.author = 'Nguyễn Tấn Anh, Bùi Nguyễn Mai Bon'
cp.subject = 'Khóa luận tốt nghiệp ngành Khoa học máy tính'

doc.save(str(OUT))
print('Đã lưu', OUT)
print('Số tài liệu tham khảo:', len(ref_order))
