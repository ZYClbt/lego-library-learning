"""Render actual connector grids and highlight the two children's contacts."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

folder=Path(__file__).resolve().parent
examples=json.loads((folder/'instances.json').read_text())
actual=next(e for e in examples if e['equality'] and e['model']==55459)
probe=json.loads((folder/'target_probe.json').read_text())
fig=plt.figure(figsize=(9.4,6.4),facecolor='#fcfaf5')
fig.text(.055,.935,'What the variable-spacing library encoded',fontsize=19,weight='bold',color='#182c36')
fig.text(.055,.89,'Connector map in the base’s local frame. Numbers are BrickNet port IDs.',fontsize=10,color='#41535b')
colors=['#127564','#b75522']
def panel(rect,e,title,description):
    ax=fig.add_axes(rect,facecolor='none')
    grid={int(k):(v[e['axis']]/20,v[2-e['axis']]/20) for k,v in e['grid'].items()}
    xs,ys=zip(*grid.values())
    ax.add_patch(FancyBboxPatch((min(xs)-.47,min(ys)-.47),max(xs)-min(xs)+.94,max(ys)-min(ys)+.94,boxstyle='round,pad=0.01,rounding_size=0.12',facecolor='#e6e7de',edgecolor='#aeb8b2'))
    ax.scatter(xs,ys,s=300,c='#fafbf6',edgecolors='#bac3bd',zorder=2)
    peers=list(dict.fromkeys(e['peers']))
    for port,peer in zip(e['ids'],e['peers']):
        x,y=grid[port];ax.scatter(x,y,s=350,c=colors[peers.index(peer)],edgecolors='white',linewidth=1.1,zorder=3)
        ax.text(x,y,str(port),ha='center',va='center',color='white',fontsize=9,weight='bold',zorder=4)
    ax.set_xlim(-4.5,4.5);ax.set_ylim(-.8,.8);ax.set_aspect('equal');ax.axis('off')
    fig.text(.06,rect[1]+.13,title,fontsize=12,weight='bold',color='#182c36')
    fig.text(.06,rect[1]+.058,description,fontsize=9,color='#41535b')
panel([.39,.65,.56,.155],actual,'Frozen library  ·  held-out 55459','1×6 brick, top studs\nTwo 2×6 bricks attach at center and right.')
fig.add_artist(Line2D([.055,.945],[.625,.625],transform=fig.transFigure,color='#ccd0c7'))
fig.text(.055,.555,'Two-ended candidate found by the targeted probe',fontsize=16,weight='bold',color='#182c36')
fig.text(.055,.51,'The same rule selects the outermost base holes as the base length changes.',fontsize=10,color='#41535b')
panel([.39,.29,.56,.15],probe['train'],'Training model 30951','1×8 brick, underside holes\nTwo matching inverted slopes, 7 pitches apart.')
panel([.39,.12,.56,.15],probe['heldout'],'Held-out model 4482','1×3 plate, underside holes\nTwo matching round plates, 2 pitches apart.')
fig.text(.055,.052,'Teal / orange = contacts with different child instances of the same part type. Child outlines omitted.',fontsize=9,color='#41535b')
fig.savefig(folder/'connector_examples.png',dpi=175,bbox_inches='tight',pad_inches=.22,facecolor=fig.get_facecolor())
