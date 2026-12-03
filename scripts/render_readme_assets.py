#!/usr/bin/env python3
"""Render a seeded illustration of the Ising dynamics for the README."""
import argparse
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    name = 'DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(str(Path(matplotlib.get_data_path())/'fonts/ttf'/name),size)


def evolve(spins, temperature, rng, parity):
    """One red/black sweep, J=k_B=1, zero field, proposal probability 0.5."""
    for color in (0,1):
        neighbors = (np.roll(spins,1,0)+np.roll(spins,-1,0)
                     +np.roll(spins,1,1)+np.roll(spins,-1,1))
        delta = 2*spins*neighbors
        proposed = rng.random(spins.shape)<0.5
        accepted = rng.random(spins.shape)<np.exp(-np.maximum(delta,0)/temperature)
        spins[(parity==color)&proposed&accepted] *= -1


def render(directory):
    directory = Path(directory)
    directory.mkdir(parents=True,exist_ok=True)
    length, sweeps, every = 16,2000,20
    temperatures = (1.5,2.27,3.5)
    labels = ('Low temperature','Near the transition','High temperature')
    rngs = [np.random.default_rng(s) for s in (2026,2027,2028)]
    lattices = [rng.choice(np.array([-1,1],dtype=np.int8),size=(length,length)) for rng in rngs]
    parity = np.indices((length,length)).sum(axis=0)%2
    title, heading, body, small = font(30,True),font(21,True),font(19),font(15)
    blue, gold = (40,87,190),(236,174,66)
    ink, muted, border = '#172B4D','#52647B','#D9E1EC'
    frames=[]
    for sweep in range(sweeps+1):
        if sweep%every==0:
            image = Image.new('RGB',(1200,650),'#F4F7FB')
            draw = ImageDraw.Draw(image)
            draw.text((38,26),'Spin configurations across temperature',font=title,fill=ink)
            draw.text((40,78),'Illustrative Monte Carlo trajectories  |  16 x 16 lattice  |  Periodic boundaries',
                      font=small,fill=muted)
            for i,(spins,temperature,label) in enumerate(zip(lattices,temperatures,labels)):
                x = 40+400*i
                draw.rounded_rectangle((x-12,115,x+332,565),radius=12,fill='white',outline=border,width=1)
                draw.text((x,132),label,font=heading,fill=ink)
                draw.text((x,165),f'T = {temperature:g}',font=body,fill=muted)
                pixels = np.where((spins>0)[...,None],np.array(blue),np.array(gold)).astype('uint8')
                panel = Image.fromarray(pixels).resize((320,320),Image.Resampling.NEAREST)
                image.paste(panel,(x,200))
                draw.rectangle((x,200,x+319,519),outline=border,width=1)
                draw.text((x,533),f'Instantaneous |m| = {abs(float(spins.mean())):.3f}',font=body,fill=ink)
            draw.text((40,593),f'Sweep {sweep:,} / {sweeps:,}',font=body,fill=ink)
            draw.text((440,593),'Random initial states; q = 0.5',font=small,fill=muted)
            draw.rectangle((840,594,858,612),fill=blue)
            draw.text((867,592),'Spin +1',font=small,fill=ink)
            draw.rectangle((1010,594,1028,612),fill=gold)
            draw.text((1037,592),'Spin -1',font=small,fill=ink)
            draw.rounded_rectangle((40,630,1160,635),radius=2,fill=border)
            if sweep:
                draw.rounded_rectangle((40,630,40+1120*sweep/sweeps,635),radius=2,fill=blue)
            frames.append(image)
        if sweep<sweeps:
            for spins,temperature,rng in zip(lattices,temperatures,rngs):
                evolve(spins,temperature,rng,parity)
    frames[-1].save(directory/'ising_dynamics.png')
    palette = frames[0].convert('P',palette=Image.Palette.ADAPTIVE,colors=128)
    indexed = [frame.quantize(palette=palette,dither=Image.Dither.NONE) for frame in frames]
    indexed[0].save(directory/'ising_dynamics.gif',save_all=True,append_images=indexed[1:],
                    duration=100,loop=0,disposal=2,optimize=False)
    print(f'Rendered {len(frames)} frames: {directory}/ising_dynamics.gif')
    print('Final illustrative |m|:',[round(abs(float(s.mean())),3) for s in lattices])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default='artifacts/readme')
    render(parser.parse_args().out)
