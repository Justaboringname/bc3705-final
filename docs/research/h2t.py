import sys, re, html
from html.parser import HTMLParser
class P(HTMLParser):
    def __init__(self):
        super().__init__(); self.out=[]; self.skip=0
    def handle_starttag(self,t,a):
        if t in ('script','style'): self.skip+=1
        if t in ('p','div','tr','h1','h2','h3','h4','h5','li','br','table','figcaption'): self.out.append('\n')
        if t in ('td','th'): self.out.append(' | ')
        if t=='math':
            d=dict(a); 
            if 'alttext' in d: self.out.append(' $'+d['alttext']+'$ '); self.skip+=1; self.inmath=True
    def handle_endtag(self,t):
        if t in ('script','style'): self.skip-=1
        if t=='math' and getattr(self,'inmath',False): self.skip-=1; self.inmath=False
    def handle_data(self,d):
        if not self.skip: self.out.append(d)
p=P(); p.feed(open(sys.argv[1],encoding='utf-8',errors='ignore').read())
t=''.join(p.out); t=re.sub(r'[ \t]+',' ',t); t=re.sub(r'\n\s*\n+','\n\n',t)
open(sys.argv[2],'w').write(t)
print(len(t))
