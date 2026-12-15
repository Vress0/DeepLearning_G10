"""Build a portable offline reader and a slide-artwork zip using only aggregate output."""
import base64
import csv
from html import escape
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from bs4 import BeautifulSoup
from markdown_it import MarkdownIt

HERE=Path(__file__).resolve().parents[1]/'reports'
OUT=HERE/'G10_PartC.html'
ZIP=HERE/'G10_PartC.zip'

def uri(raw,mime):
    return 'data:'+mime+';base64,'+base64.b64encode(raw).decode('ascii')

def plot(path):
    return uri(path.with_suffix('.svg').read_bytes(),'image/svg+xml')

def check_csv(path):
    with path.open(encoding='utf-8-sig') as fd:
        header=next(csv.reader(fd))
    if set(header)&{'text','prompt_id','id','input_sha256'}:
        raise ValueError('article-level data cannot go in a report')

def build():
    documents=[('EXPERIMENT_REPORT.md','研究結果'),('V9.md','V9 實驗結果'),
               ('LEAKAGE_AUDIT.md','驗證與限制'),('NEXT_STEPS.md','下一步')]
    targets={fn:'page'+str(i) for i,(fn,_) in enumerate(documents)}
    sections=[]
    nav=[]
    figures=sorted((HERE.parent/'figures').glob('*.svg'))
    assert len(figures)==10
    links=set()
    for i,(filename,short) in enumerate(documents):
        md=MarkdownIt('commonmark',{'html':False}).enable('table')
        soup=BeautifulSoup(md.render((HERE/filename).read_text()),'html.parser')
        soup.h1['id']=targets[filename]
        nav.append(f'<a class="major" href="#page{i}">{short}</a>')
        for j,h in enumerate(soup.find_all('h2')):
            tag=f's{i}-{j}'
            h['id']=tag
            nav.append(f'<a href="#{tag}">{escape(h.get_text())}</a>')
        for img in soup.find_all('img'):
            path=(HERE/img['src']).resolve()
            assert path.parent==HERE.parent/'figures'
            img['src']=plot(path)
            img['width']='3840'
            img['height']='2160'
        for a in soup.find_all('a'):
            url=a['href']
            path=HERE/url
            if url in targets:
                a['href']='#'+targets[url]
            elif url.startswith('../figures/'):
                a['href']='#'+path.stem
            elif url.startswith('../results/') and path.suffix=='.csv':
                check_csv(path)
                a['download']=path.name
                a['href']=uri(b'\xef\xbb\xbf'+path.read_bytes(),'text/csv')
                links.add(path.name)
            elif url.startswith('https://'):
                a['rel']='noreferrer'
            else:
                # Relative references to the original repository should not dangle in a shared file.
                a.name='span'
                a.attrs={'class':'ref','title':'原專案檔案 '+url}
        for t in soup.find_all('table'):
            t.wrap(soup.new_tag('div',attrs={'class':'scroll'}))
        sections.append('<section>'+str(soup)+'</section>')
    nav.append('<a class="major" href="#figures">簡報圖庫</a>')
    gallery=['<section><h1 id="figures">簡報圖庫</h1>']
    for f in figures:
        gallery.append(f'<figure id="{f.stem}"><img src="{plot(f)}" alt="{f.stem}" width="3840" height="2160">'
                       f'<figcaption>{f.stem}　<a download="{f.name}" href="{plot(f)}">下載 SVG</a></figcaption></figure>')
    sections.extend(gallery+['</section>'])
    style="""
    *{box-sizing:border-box}html{scroll-padding-top:32px}
    body{margin:0;background:#f4f7fb;color:#142d49;font:16px/1.84 -apple-system,BlinkMacSystemFont,'PingFang TC','Noto Sans TC',sans-serif}
    main{display:grid;grid-template-columns:232px minmax(0,1fr);max-width:1350px;margin:0 auto}
    aside{padding:40px 22px 40px 18px;position:sticky;top:0;max-height:100vh;overflow:auto}
    .brand{color:#2155b6;font-size:12px;letter-spacing:.14em;font-weight:750}
    nav a{font-size:13px;display:block;padding:5px 0;line-height:1.65;text-decoration:none;color:#52677e}
    nav a.major{font-size:16px;margin-top:20px;color:#142d49;font-weight:700}
    a{color:#1b59b7;text-underline-offset:4px;overflow-wrap:anywhere}
    a:hover,nav a:hover{color:#087866;text-decoration:underline}
    article{background:white;padding:46px clamp(22px,4vw,72px);min-width:0}
    section+section{margin-top:70px;border-top:2px solid #2155b6;padding-top:35px}
    h1,h2,h3{line-height:1.45;text-wrap:balance}h1{font-size:clamp(25px,3vw,36px);margin:0 0 12px}
    h2{font-size:24px;border-top:1px solid #cfdae9;margin-top:44px;padding-top:26px}
    h3{font-size:19px;margin:30px 0 16px}blockquote{margin:26px 0;border-left:4px solid #04806d;background:#eff8f5;padding:16px 22px}
    blockquote p{margin:0}.scroll{overflow-x:auto;margin:20px 0}table{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}
    th,td{padding:10px 12px;border-bottom:1px solid #d9e2ef;line-height:1.55;text-align:left;vertical-align:top}
    th{background:#172f4b;color:white;white-space:nowrap}tr:nth-child(even){background:#f5f8fc}li{margin:.65em 0}
    code{white-space:normal;overflow-wrap:anywhere;font-size:.9em;color:#385775}img{display:block;width:100%;height:auto;border:1px solid #dfe7f1}
    figure{margin:30px 0}figcaption,.ref{font-size:14px;color:#52677e}figcaption{text-align:center}
    @media(max-width:930px){main{display:block}aside{position:static;padding:16px 20px}nav a{display:none}
    nav a.major{display:inline-block;margin:10px 12px 0 0;font-size:14px}article{padding:24px 18px}td,th{min-width:80px}}
    @media print{main{display:block}body{font-size:11pt}aside{display:none}article{padding:0}tr,figure,img{break-inside:avoid}h1,h2,h3{break-after:avoid}
    section+section{break-before:page}.scroll{overflow:visible}table{font-size:9pt}th{color:#142d49}}
    """
    html='''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>G10 · Part C｜Name That LLM 研究結果</title><style>'''+style+'''</style>
    <main><aside><div class="brand">G10　/　PART C</div><nav>'''+''.join(nav)+'''</nav></aside>
    <article>'''+''.join(sections)+'''</article></main></html>'''
    doc=BeautifulSoup(html,'html.parser')
    assert all(doc.find(id=a['href'][1:]) for a in doc.select('a[href^="#"]'))
    assert all(img['src'].startswith('data:image/svg+xml') for img in doc.find_all('img'))
    assert len(doc.find_all('table'))>=10 and len(links)>=15
    OUT.write_text(html)
    with ZipFile(ZIP,'w',compression=ZIP_DEFLATED) as z:
        z.write(OUT,OUT.name)
        for f in figures:
            for path in [f,f.with_suffix('.png')]:
                z.write(path,str(path.relative_to(HERE.parent)))
    with ZipFile(ZIP) as z:
        assert z.testzip() is None and len(z.namelist())==1+2*len(figures)
        assert all(name==OUT.name or name.startswith('figures/') for name in z.namelist())
    print('Verified',len(links),'aggregate tables,',len(figures),'charts, HTML and archive')

if __name__=='__main__':
    build()
