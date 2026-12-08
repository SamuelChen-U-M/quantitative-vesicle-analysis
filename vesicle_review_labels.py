"""Place Step 5 annotations in screen space, clear of segmented objects.

All coordinates are logical pixels. Protected rectangles include even masks with
no measurement row. If no clear leader and label fit, the object stays in the
picker rather than falling back to a label on the membrane.
"""
from collections import defaultdict
from dataclasses import dataclass
from math import cos, sin, radians, floor
import numpy as np
from scipy.ndimage import find_objects


def object_boxes(mask):
    """Tight pixel-edge boxes; don't allocate a list indexed by a huge sparse ID."""
    maximum = int(np.max(mask, initial=0))
    if maximum <= 0:
        return {}
    if maximum > 65536:
        ids = np.unique(mask[mask > 0])
        dense = np.zeros(mask.shape, np.int32)
        used = mask > 0
        dense[used] = np.searchsorted(ids, mask[used])+1
        pairs = zip(ids, find_objects(dense))
    else:
        pairs = enumerate(find_objects(mask, max_label=maximum), 1)
    return {int(n): (x.start-.5, y.start-.5, x.stop-.5, y.stop-.5)
            for n, section in pairs if section is not None for y, x in [section]}


def pad(box, amount):
    a,b,c,d = box
    return a-amount,b-amount,c+amount,d+amount


def intersects(a,b):
    return a[0]<=b[2] and a[2]>=b[0] and a[1]<=b[3] and a[3]>=b[1]


def segment_hits(line, box):
    x,y,u,v = line
    t0,t1 = 0.,1.
    for p,delta,low,high in ((x,u-x,box[0],box[2]),(y,v-y,box[1],box[3])):
        if abs(delta)<1e-8:
            if p<low or p>high:
                return False
        else:
            a,b=(low-p)/delta,(high-p)/delta
            t0,t1=max(t0,min(a,b)),min(t1,max(a,b))
            if t1<t0:
                return False
    return True


def envelope(line):
    x,y,u,v = line
    return min(x,u),min(y,v),max(x,u),max(y,v)


class Neighbors:
    """Avoid testing every label against every object in a large field."""
    def __init__(self):
        self.cells=defaultdict(list)

    @staticmethod
    def cells_for(box):
        a,b,c,d=(floor(v/48) for v in box)
        return ((i,j) for i in range(a,c+1) for j in range(b,d+1))

    def put(self, box, value):
        for cell in self.cells_for(box):
            self.cells[cell].append(value)

    def nearby(self, box):
        return {v for cell in self.cells_for(box) for v in self.cells.get(cell,())}


@dataclass(frozen=True)
class Callout:
    box: tuple
    leader: tuple


DIRECTIONS = tuple((cos(radians(a)),sin(radians(a))) for a in
                   (-55,-125,55,125,0,180,-90,90,-25,-155,25,155,-72,-108,72,108))


def place_callouts(boxes, sizes, view, clearance=3.):
    """sizes is in priority order; never fall back to overlapping geometry."""
    if not sizes:
        return {}
    objects, chips, leads = Neighbors(),Neighbors(),Neighbors()
    guarded = {n:pad(box,clearance) for n,box in boxes.items()}
    for n,box in guarded.items():
        objects.put(box,n)
    result = {}
    for n,(width,height) in sizes.items():
        left,top,right,bottom=guarded[n]
        cx,cy=(left+right)/2,(top+bottom)/2
        for gap in (6,12,22,36,54,80):
            for dx,dy in DIRECTIONS:
                radius=min((right-left)/max(2*abs(dx),1e-9),(bottom-top)/max(2*abs(dy),1e-9))
                x,y=cx+dx*radius,cy+dy*radius
                u,v=x+dx*gap,y+dy*gap
                a=u-(width if dx<-.35 else width/2 if dx<=.35 else 0)
                b=v-(height if dy<-.35 else height/2 if dy<=.35 else 0)
                box=(a,b,a+width,b+height)
                if a<2 or b<2 or box[2]>view[0]-2 or box[3]>view[1]-2:
                    continue
                if any(intersects(box,guarded[m]) for m in objects.nearby(box)):
                    continue
                padded=pad(box,2)
                if any(intersects(padded,result[m].box) for m in chips.nearby(padded)):
                    continue
                line=(x,y,u,v)
                span=pad(envelope(line),1.5)
                if any(m!=n and segment_hits(line,guarded[m]) for m in objects.nearby(span)):
                    continue
                if any(segment_hits(line,pad(result[m].box,1.5)) for m in chips.nearby(span)):
                    continue
                if any(segment_hits(result[m].leader,padded) for m in leads.nearby(padded)):
                    continue
                # Avoid crossing older leaders. Conservatively reserve their short envelopes.
                if any(intersects(span,envelope(result[m].leader)) for m in leads.nearby(span)):
                    continue
                result[n]=Callout(box,line)
                chips.put(box,n)
                leads.put(envelope(line),n)
                break
            if n in result:
                break
    return result

