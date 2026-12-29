"""Illustrate a validation fork (not a scored sample selection or policy output)."""
import torch
from PIL import Image,ImageDraw,ImageFont
from compare6 import D,Compare,episodes,patches,FWD,OFFSETS,move,align
from audit_compare6 import unpatch


@torch.no_grad()
def illustrate():
    torch.set_num_threads(3)
    folder = D/'comparison'
    model = Compare().eval()
    model.load_state_dict(torch.load(folder/'last.pt',map_location='cpu',weights_only=True))
    name,(_,_,future,_) = next(episodes('valid'))
    # First nontrivial 56-frame pair by raw pixel evidence, independent of model scores.
    a,b = patches(future[:,0,1]),patches(future[:,1,1])
    amount = ((a-b).abs().mean((2,3))>=5/255).sum(1)
    i = int(torch.where((amount>=8)&(amount<=48))[0][0])
    a,b = a[i:i+1],b[i:i+1]
    j = OFFSETS.index((1,-2))
    q = move(1-b,FWD[j:j+1])
    z = model.encode(a)
    got,aligned = align(z,model.encode(q))
    mask = (model.difference(z,aligned)[0]>0).reshape(12,16)
    recovered = move(1-q,FWD.flip(0)[got])
    img = Image.new('RGB',(1200,370),'#101925')
    pen = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=18)
    pen.text((16,10),f'DD2    /    {name}    /    fork {i}    /    +56 frames',font=font,fill='#a3c6dd')
    for ix,(text,v) in enumerate([('01   Wait',a),('02   Action + shift + invert',q),
                                  ('03   Aligned  /  predicted change',recovered)]):
        x = 12+ix*396
        pen.text((x,43),text,font=font,fill='#ffcf73' if ix==2 else '#ebf4ff')
        raw = (unpatch(v)[0].permute(1,2,0)*255).round().byte().numpy()
        img.paste(Image.fromarray(raw).resize((384,288),Image.Resampling.NEAREST),(x,72))
    for y,x in mask.nonzero().tolist():
        left,top = 804+24*x,72+24*y
        pen.rectangle((left,top,left+23,top+23),outline='#ffcc5c',width=2)
    img.save(folder/'example.png')
    print(name,i,OFFSETS[got.item()],int(mask.sum()),int(amount[i]))


if __name__=='__main__':
    illustrate()
