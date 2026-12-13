"""Shared offline encoding and synthetic audio for the two G1 films."""
from functools import lru_cache
import hashlib
import math
from pathlib import Path
import subprocess
import wave

import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import ImageFont

FPS, WIDTH, HEIGHT = 25, 1920, 1080
BG, PANEL, LINE = "#080e18", "#111c2c", "#2b3a50"
WHITE, MUTED, MINT, PURPLE, AMBER = "#edf4fc", "#a7b9cf", "#6ce9be", "#baafff", "#f5c77e"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@lru_cache(maxsize=64)
def font(size, bold=False, mono=False, hebrew=False):
    if hebrew:
        path = "/System/Library/Fonts/Supplemental/Arial Unicode.ttf"
    elif mono:
        path = "/System/Library/Fonts/SFNSMono.ttf"
    else:
        path = "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf"
    return ImageFont.truetype(path, size)


def original_score(path,duration,growth_times):
    """An original, deterministic synth bed; not simulated microphone audio."""
    sr=48000
    n=round(duration*sr)
    sound=np.zeros((n,2),np.float64)
    rng=np.random.default_rng(90210)

    def note(start,seconds,freq,amplitude,kind="pad",pan=0.):
        offset=round(start*sr);length=min(round(seconds*sr),n-offset)
        if offset<0 or length<=0:
            return
        t=np.arange(length)/sr
        if kind=="kick":
            signal=np.sin(2*np.pi*(40*t+4*(1-np.exp(-t*22))))*np.exp(-t*20)
        elif kind=="hat":
            noise=rng.normal(0,1,length)
            signal=(noise-np.r_[0,noise[:-1]])*.25*np.exp(-t*100)
        elif kind=="pluck":
            signal=(np.sin(2*np.pi*freq*t)+.22*np.sin(2*np.pi*freq*2*t))*np.exp(-t*8)
            signal*=np.minimum(t/.006,1)
        else:
            signal=np.sin(2*np.pi*freq*t)+.15*np.sin(2*np.pi*freq*2.002*t)
            signal*=np.minimum(t/.8,1)*np.minimum((seconds-t)/1.2,1)
        signal*=amplitude
        sound[offset:offset+length,0]+=signal*math.sqrt((1-pan)*.5)
        sound[offset:offset+length,1]+=signal*math.sqrt((1+pan)*.5)

    chords=((110.,130.8128,164.8138,220.),(87.3071,110.,130.8128,174.6141),
            (130.8128,164.8138,195.9977,261.6256),(97.9989,123.4708,146.8324,195.9977))
    for start in np.arange(0,duration,8):
        chord=chords[int(start//8)%4]
        for i,freq in enumerate(chord):
            note(float(start),9.,freq,.032,pan=-.6+i*.4)
    for beat in np.arange(0,duration,.5):
        if beat>4 and beat<duration-4:
            note(float(beat),.3,45.,.24,"kick")
            note(float(beat+.25),.09,1.,.042,"hat",.3)
        chord=chords[int(beat//8)%4]
        freq=chord[int(beat*2)%4]*4
        note(float(beat),.45,freq,.034 if beat<4 else .052,"pluck",math.sin(beat)*.6)
    for at in growth_times:
        note(at,.45,1318.51,.09,"pluck",-.25)
        note(at+.09,.45,1975.53,.045,"pluck",.25)
    ramp=np.arange(n)/sr
    sound*=np.minimum(ramp/2,1)[:,None]*np.minimum((duration-ramp)/3,1)[:,None]
    sound=np.tanh(sound*1.7)
    peak=float(np.max(np.abs(sound)))
    if peak>.89:
        sound*=.89/peak
    pcm=(sound*32767).astype("<i2")
    with wave.open(str(path),"wb") as stream:
        stream.setnchannels(2);stream.setsampwidth(2);stream.setframerate(sr);stream.writeframes(pcm.tobytes())
    return {"original_synthesis":True,"sample_rate":sr,"channels":2,"frames":n,
            "peak":float(np.max(np.abs(sound))),"not_simulator_microphone_audio":True,"sha256":sha(path)}


def writer(path):
    return imageio.get_writer(str(path),fps=FPS,codec="libx264",quality=8,macro_block_size=1,
        ffmpeg_params=["-pix_fmt","yuv420p","-preset","fast","-crf","18","-movflags","+faststart"])


def mux(silent,target):
    reader=imageio.get_reader(str(silent));frames=reader.count_frames();reader.close()
    seconds=frames/FPS
    audio=target.with_suffix(".wav")
    score=original_score(audio,seconds,[])
    ffmpeg=imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.run([ffmpeg,"-v","error","-y","-i",str(silent),"-i",str(audio),"-c:v","copy","-c:a","aac",
        "-b:a","160k","-shortest","-movflags","+faststart",str(target)],check=True)
    return dict(path=str(target.resolve()),frames=frames,seconds=seconds,sha256=sha(target),score=score)
