#!/usr/bin/env python3
"""Animated diagram for the KV cache post (motion spec: goals/content/visual-identity.md s7).
Data from make_kv_speedup.py: 64 and 256 new tokens; cache 250/250, naive 242/179 tokens/sec.
Output: kv-speedup-animated.svg"""
import base64, pathlib, sys
sys.path.insert(0, "/home/noah/projects/personal/goals/content")
from motion import sync
DIR = pathlib.Path(__file__).parent
FONTS = pathlib.Path("/home/noah/projects/personal/goals/content/2026-11-04/all-ledger-you-cant-edit/fonts")
face = lambda w: ("@font-face{font-family:\"RM\";font-weight:%d;src:url(data:font/woff2;base64,%s) format(\"woff2\");}"
                  % (w, base64.b64encode((FONTS / f"roboto-mono-{w}.woff2").read_bytes()).decode()))
BASE = """text{font-family:"RM",ui-monospace,monospace;fill:#1a1a1a;}
.card{fill:#fafafa;stroke:#e6e6e6;}
.box{fill:#fff;stroke:#e6e6e6;stroke-width:1.2;} .box.us{stroke:#1f6feb;stroke-width:2;}
.bt{font-size:12px;font-weight:600;text-anchor:middle;} .bs{font-size:10px;fill:#6b7280;text-anchor:middle;}
.w{stroke:#1f6feb;stroke-width:1.6;} .w-h{fill:#1f6feb;} .a{stroke:#d97706;stroke-width:1.6;} .a-h{fill:#d97706;}
.rule{font-size:12px;font-weight:500;text-anchor:middle;} .rulebox{fill:#eef4ff;stroke:#1f6feb;stroke-width:1.2;}
.pkt{opacity:0;}"""

Y = lambda v: round(230 - (v - 150) / 125 * 190, 1)
X0, X1 = 160, 560
def draw(name, t0, t1):
    p = lambda t: round(t / 12 * 100, 2)
    return (f"@keyframes {name}{{0%,{p(t0)}%{{stroke-dashoffset:1}}{p(t1)}%,88%{{stroke-dashoffset:0}}94%,100%{{stroke-dashoffset:1}}}}"
            f".{name}{{stroke-dasharray:1;animation:{name} 12s ease-out infinite both;}}")
grid = "".join(f'<line x1="110" x2="640" y1="{Y(v)}" y2="{Y(v)}" stroke="#e6e6e6"/><text x="104" y="{Y(v)+4}" class="lab" style="text-anchor:end">{v}</text>' for v in (150, 200, 250))
svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 320" role="img" aria-label="Tokens per second as generation gets longer, from 64 to 256 new tokens. The KV cache stays flat at about 250. The naive path drops from 242 to 179, so the cache is 1.4x faster at 256 tokens.">
<style>
{face(400)}{face(500)}{face(600)}
{BASE}
.lab{{font-size:11px;fill:#6b7280;}} .val{{font-size:11px;font-weight:600;}}
@media (prefers-reduced-motion: no-preference){{{draw("d1", 1.0, 3.0)}{draw("d2", 3.2, 6.0)}}}
/*MOTION*/
</style>
<rect class="card" x=".5" y=".5" width="759" height="319" rx="8"/>
<text x="40" y="26" class="bt" style="text-anchor:start">Decode throughput as the sequence grows</text>
{grid}
<line x1="110" x2="110" y1="40" y2="230" stroke="#9aa0a6"/><line x1="110" x2="640" y1="230" y2="230" stroke="#9aa0a6"/>
<text x="{X0}" y="246" class="lab" style="text-anchor:middle">64</text><text x="{X1}" y="246" class="lab" style="text-anchor:middle">256</text>
<text x="360" y="246" class="lab" style="text-anchor:middle">new tokens generated</text>
<text x="40" y="150" class="lab" transform="rotate(-90 40 150)" style="text-anchor:middle">tokens / sec</text>
<line x1="{X0}" y1="{Y(250)}" x2="{X1}" y2="{Y(250)}" pathLength="1" class="d1" stroke="#1f6feb" stroke-width="2.6"/>
<line x1="{X0}" y1="{Y(242)}" x2="{X1}" y2="{Y(179)}" pathLength="1" class="d2" stroke="#d97706" stroke-width="2.2"/>
<g data-m="show:1.0"><circle cx="{X0}" cy="{Y(250)}" r="4.5" class="w-h"/><circle cx="{X0}" cy="{Y(242)}" r="4.5" class="a-h"/>
<text x="150" y="{Y(250)-6}" class="val" style="fill:#1f6feb;text-anchor:end">250</text><text x="150" y="{Y(242)+12}" class="val" style="fill:#b45309;text-anchor:end">242</text></g>
<text x="{X0}" y="{Y(250)-18}" class="val" style="fill:#1f6feb" data-m="show:1.4">KV cache, flat</text>
<text x="{X0}" y="172" class="val" style="fill:#b45309" data-m="show:3.4">naive (recompute each step)</text>
<g data-m="show:3.0"><circle cx="{X1}" cy="{Y(250)}" r="4.5" class="w-h"/><text x="572" y="{Y(250)+4}" class="val" style="fill:#1f6feb">250</text></g>
<g data-m="show:6.0"><circle cx="{X1}" cy="{Y(179)}" r="4.5" class="a-h"/><text x="572" y="{Y(179)+4}" class="val" style="fill:#b45309">179</text></g>
<g data-m="show:6.8"><line x1="612" x2="612" y1="{Y(250)}" y2="{Y(179)}" stroke="#6b7280" stroke-width="1.2"/>
<text x="622" y="{(Y(250)+Y(179))/2+5}" style="font-size:16px;font-weight:600;fill:#1f6feb">1.4x</text></g>
<g data-m="show:8.0"><rect x="150" y="262" width="460" height="34" rx="6" class="rulebox"/>
<text x="380" y="284" class="rule">the cache stays flat, naive slows as it grows</text></g>
</svg>
'''
(DIR / "kv-speedup-animated.svg").write_text(sync(svg))
