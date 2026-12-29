"""Show every step of the first validation window with a health-bar drop."""
import json
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import torch
from audit_nested8 import LAST, restore
from event_cache import D, T, read
from data import raw_episode


@torch.inference_mode()
def draw():
    net = restore('nested',json.loads((LAST/'fit.json').read_text()))
    for name,(x,a,y,hud) in read('valid'):
        hits = hud[:,:,1].any(-1).nonzero()
        if len(hits):
            break
    j = int(hits[0,0])
    out,mask,_ = net(x[j:j+1],a[j:j+1])
    rgb,_ = raw_episode(D/'clips'/name)
    image = Image.new('RGB',(1056,544),'#101824')
    ink = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=16)
    def label(x,y,text,color='#ecf2ff'):
        ink.text((x,y),text,font=font,fill=color)
    label(10,7,f'ROUND 08     /     {name}    /    window {j}     /     8 consecutive decisions')
    label(10,35,'CYAN   encoded now','#53eaff')
    label(240,35,'GREEN   predicted change','#61ff94')
    label(518,35,'RED   missed change','#ff716b')
    label(780,35,'AMBER   false alarm','#ffc747')
    for t in range(T):
        frame = rgb[j*T+t,:,:96].transpose(1,2,0)
        tile = Image.fromarray(np.rint(frame/4).astype('u1')).resize((256,192),Image.Resampling.NEAREST)
        left,top = 6+262*(t%4),83+230*(t//4)
        image.paste(tile,(left,top))
        count = int(mask[0,t].sum())
        event = '  HP drop' if hud[j,t,1] else ''
        label(left,top-22,f'{t+1:02d}    {count:02d} / 48{event}')
        for k in range(48):
            u,v = left+32*(k%8),top+32*(k//8)
            if mask[0,t,k]:
                ink.rectangle((u,v,u+31,v+31),outline='#53eaff')
            hit,pred = bool(y[j,t,k]),bool(out[0,t,k,0]>=0)
            if hit or pred:
                color = '#61ff94' if hit and pred else '#ff716b' if hit else '#ffc747'
                ink.ellipse((u+12,v+12,u+20,v+20),fill=color,outline='black')
    image.save(LAST/'example.png')
    print(name,j)


if __name__=='__main__':
    draw()
