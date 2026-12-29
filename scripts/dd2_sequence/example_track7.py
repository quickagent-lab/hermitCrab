"""Validation illustration, not a metric. First hit and first miss with two nonzero moves."""
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from audit_track7 import load_frozen
from track7 import ROOT, D, appearance, read
from track_cache import CENTERS, raw_episode, FORK


@torch.no_grad()
def main():
    torch.set_num_threads(3)
    net,track,_,_ = load_frozen()
    name,d = next(read('valid'))
    f = D/'clips'/name
    x,_ = raw_episode(f)
    steps = np.fromfile(f/'forks.bin',dtype=FORK)['step']
    raw = np.fromfile(f/'fork_rgb.u8',dtype='u1').reshape(-1,3,6,3,120,128)
    z = appearance(net,d['tiles'],False).view(-1,10,128)
    score = track(z)[:,0]
    hit = score[:,0]>score[:,1:].amax(1)
    moving = d['ids'][:,0]!=d['ids'][:,1]
    canvas = Image.new('RGB',(1200,800),'#111c29')
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=19)
    draw.text((16,10),f'DD2   /   {name}    |    cyan: history     amber: prediction     green: proxy target',
              font=font,fill='#d8eaff')
    for row,correct in enumerate([True,False]):
        i = int(torch.where(moving & (hit==correct))[0][0])
        fork,arm,start = d['origin'][i].tolist()
        ids = d['ids'][i]
        choice = int(score[i].argmax())
        order = [np.rint(x[steps[fork],:,:96]/4.).astype('uint8')]
        order += [raw[fork,arm,t,:,:96] for t in [1,3,4,5]]
        for col,v in enumerate(order[start:start+3]):
            left,top = 12+396*col,82+row*384
            label = ['matched','missed'][row] if col==2 else 'history'
            title = f'{label}    /    +{(start+col)*8} frames'
            draw.text((left,top-32),title,font=font,fill='#d8eaff')
            img = Image.fromarray(v.transpose(1,2,0)).resize((384,288),Image.Resampling.NEAREST)
            canvas.paste(img,(left,top))
            marks = [(col,'#45e7ff',0)] if col<2 else [(2,'#5aff91',0),(choice+2,'#ffb934',3)]
            for ix,color,pad in marks:
                cy,cx = CENTERS[ids[ix]].tolist()
                x0,y0 = left+cx*3,top+cy*3
                draw.rectangle((x0-24+pad,y0-24+pad,x0+23-pad,y0+23-pad),outline=color,width=3)
        print(name,i,fork,arm,start,correct,choice)
    canvas.save(ROOT/'last'/'example.png')


if __name__=='__main__':
    main()
