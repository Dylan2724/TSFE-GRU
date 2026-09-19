"""Render the reviewed Markdown as a manuscript with native editable Word math.

Run with the Codex bundled Python. MathML is transformed by Microsoft's MML2OMML
stylesheet; every emitted formula is checked visually in the final Word export.
"""
from pathlib import Path
import re
from copy import deepcopy
from xml.sax.saxutils import escape
from lxml import etree
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.opc.constants import RELATIONSHIP_TYPE as RT

HERE=Path(__file__).resolve().parent
text=(HERE/'comment_v1.md').read_text(encoding='utf8')
prefix,tail=text.split('## Figure Caption\n')
caption,references=tail.split('## References\n')
text=prefix+'## References\n'+references+'\n## Figure Caption\n'+caption
transform=etree.XSLT(etree.parse(r'C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL'))
def atom(s):
    return ''.join(f'<mn>{c}</mn>' if c.isdigit() else f'<mi>{escape(c)}</mi>' if c.isalpha() else f'<mo>{escape(c)}</mo>' for c in s)
def row(s):return '<mrow>'+s+'</mrow>'
def sub(a,b):return '<msub>'+atom(a)+row(atom(b))+'</msub>'
def sup_sub(a,b,c):return '<msubsup>'+atom(a)+row(atom(b))+'<mtext>'+c+'</mtext></msubsup>'
def frac(a,b):return '<mfrac>'+row(atom(a))+row(atom(b))+'</mfrac>'
def space():return '<mtext xml:space="preserve">\u2003</mtext>'
def summ(lo,hi):return '<munderover><mo>∑</mo>'+row(atom(lo))+row(atom(hi))+'</munderover>'
def op(s):return atom(s)
def calF():return '<msub><mi mathvariant="script">F</mi><mi>t</mi></msub>'
inline={
 'k=6':atom('k=6'),'s-6':atom('s−6'),'s+6':atom('s+6'),'t':atom('t'),'T_t':sub('T','t'),
 r'\mathcal{F}_t':calF(),
 r'\mathcal{F}_t=\sigma(y_\tau:\tau\leq t)':calF()+op('=σ(')+sub('y','τ')+op(':τ≤t)'),
 r'y_{t+1},\ldots,y_{t+6}':sub('y','t+1')+op(',…,' )+sub('y','t+6'),
 r'13(T_s-T_{s-1})=y_{s+6}-y_{s-7}':op('13(')+sub('T','s')+op('−')+sub('T','s−1')+op(')=')+sub('y','s+6')+op('−')+sub('y','s−7'),
 '(1,2,2,2,2,2,1)/12':op('(1,2,2,2,2,2,1)/12')}
displays=[
 sub('y','s')+op('=')+sub('T','s')+op('+')+sub('S','s')+op('+')+sub('R','s')+op(',')+space()+sub('T','s')+op('=')+frac('1','m')+summ('j=−k','k')+sub('y','s+j')+op(',')+space()+op('m=2k+1'),
 sub('y','t+L')+op('=13(')+sub('T','t+L−6')+op('−')+sub('T','t+L−7')+op(')+')+sub('y','t+L−13')+op(',')+space()+op('L=1,…,6'),
 sup_sub('T','s','causal')+op('=')+frac('1','13')+summ('j=0','12')+sub('y','s−j'),
 sup_sub('T','s','EWMA')+op('=α')+sub('y','s')+op('+(1−α)')+sup_sub('T','s−1','EWMA')+op(',')+space()+op('α=')+frac('1','7')]
def math(fragment):
    mml=etree.fromstring(('<math xmlns="http://www.w3.org/1998/Math/MathML">'+row(fragment)+'</math>').encode())
    return deepcopy(transform(mml).getroot())

doc=Document();section=doc.sections[0]
for border in list(doc.styles.element.iter(qn('w:pBdr'))):border.getparent().remove(border)
for flag in list(doc.settings.element.iter(qn('w:evenAndOddHeaders'))):flag.getparent().remove(flag)
for flag in list(section._sectPr.iter(qn('w:titlePg'))):flag.getparent().remove(flag)
section.page_width=Inches(8.5);section.page_height=Inches(11)
section.top_margin=section.bottom_margin=Inches(.8)
section.left_margin=section.right_margin=Inches(1)
section.header_distance=section.footer_distance=Inches(.35)
for name in ['Normal','Title','Heading 1','Heading 2','Caption','List Bullet']:
    st=doc.styles[name];st.font.name='Times New Roman';st.font.color.rgb=RGBColor(0,0,0)
    fonts=st.element.find('.//'+qn('w:rFonts'))
    if fonts is not None:
        for attr in list(fonts.attrib):
            if attr.endswith('Theme'):del fonts.attrib[attr]
    st.font.size=Pt(11.5)
    st.paragraph_format.space_after=Pt(6)
    st.paragraph_format.line_spacing=1.25
doc.styles['Title'].font.size=Pt(15);doc.styles['Title'].font.bold=True
doc.styles['Title'].paragraph_format.space_after=Pt(12)
for name in ['Heading 1','Heading 2']:
    doc.styles[name].font.size=Pt(12);doc.styles[name].font.bold=True
    doc.styles[name].paragraph_format.space_before=Pt(10)
    doc.styles[name].paragraph_format.keep_with_next=True
doc.styles['Caption'].font.size=Pt(10.5)
doc.styles['Caption'].font.bold=False
doc.styles['Caption'].font.italic=False
doc.styles['Caption'].paragraph_format.line_spacing=1.1
normal=doc.styles['Normal'].paragraph_format;normal.widow_control=True
footer=section.footer.paragraphs[0];footer.alignment=WD_ALIGN_PARAGRAPH.CENTER
r=footer.add_run();field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');r._r.addnext(field)
section.header.paragraphs[0].text=''

def hyperlink(p,label,url):
    link=OxmlElement('w:hyperlink');link.set(qn('r:id'),p.part.relate_to(url,RT.HYPERLINK,is_external=True))
    r=OxmlElement('w:r');props=OxmlElement('w:rPr');color=OxmlElement('w:color');color.set(qn('w:val'),'000000');props.append(color);r.append(props)
    t=OxmlElement('w:t');t.text=label;r.append(t);link.append(r);p._p.append(link)

token=re.compile(r'(\\\(.*?\\\)|\*\*.*?\*\*|`[^`]+`|\[[^\]]+\]\([^\)]+\)|\*[^*]+\*)')
def addtext(p,value):
    for part in token.split(value):
        if not part:continue
        if part.startswith(r'\('):
            key=part[2:-2];assert key in inline,key;p._p.append(math(inline[key]))
        elif part.startswith('**'):
            p.add_run(part[2:-2]).bold=True
        elif part.startswith('`'):
            r=p.add_run(part[1:-1]);r.font.name='Consolas';r.font.size=Pt(10)
        elif part.startswith('['):
            match=re.match(r'\[([^\]]+)\]\(([^\)]+)\)',part);hyperlink(p,match[1],match[2])
        elif part.startswith('*'):p.add_run(part[1:-1]).italic=True
        else:p.add_run(part)

equation_index=0
for block in [x.strip() for x in re.split(r'\n\s*\n',text) if x.strip()]:
    if block.startswith('# '):
        p=doc.add_paragraph(style='Title');addtext(p,block[2:]);continue
    if block.startswith('## '):
        heading=block[3:]
        if heading=='Main Text':continue
        if heading=='Figure Caption':
            doc.add_page_break();doc.add_heading('Figure 1',level=1)
            p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
            p.add_run().add_picture(str(HERE/'figure1_v1.png'),width=Inches(6.5))
            p.paragraph_format.keep_with_next=True
            continue
        doc.add_heading(heading,level=1);continue
    if block.startswith('### '):
        p=doc.add_heading(block[4:],level=1)
        if block.startswith('### 1.'):p.paragraph_format.page_break_before=True
        continue
    if block.startswith(r'\['):
        p=doc.add_paragraph();p.alignment=WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before=Pt(6);p.paragraph_format.space_after=Pt(8)
        display=OxmlElement('m:oMathPara')
        display.append(math(displays[equation_index]+space()+op(f'({equation_index+1})')))
        p._p.append(display)
        equation_index+=1;continue
    if block.startswith('- '):
        for line in block.splitlines():
            p=doc.add_paragraph(style='List Bullet');addtext(p,line[2:])
        continue
    p=doc.add_paragraph(style='Caption' if block.startswith('**Figure 1.') else 'Normal')
    addtext(p,block)
assert equation_index==4
doc.core_properties.title=text.splitlines()[0][2:]
doc.core_properties.subject='Temporal causality of PDO decomposition and controlled forecasting reconstruction'
doc.core_properties.author=''
doc.core_properties.keywords='PDO; GRU; decomposition; forecasting; Comment'
doc.save(HERE/'comment_v1.docx')
print('Created',HERE/'comment_v1.docx')
