"""Reproduce the README chart after installing the plot extra."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from fringebudget import project
from fringebudget.__main__ import example

r = project(*example(), field_ratio=1e-6, band_hz=(10, 50), nperseg=4096)
f = r.frequency_hz
sel = (f >= 10) & (f <= 50)
df = f[1]
upper = r.envelope()[1]
combined = np.linalg.norm(upper[sel]) * np.sqrt(df) * 1e15
angles = np.linspace(0, 180, 181)
rms = [np.linalg.norm(r.asd(np.deg2rad(a))[sel]) * np.sqrt(df)*1e15 for a in angles]
ink, teal, orange, gray = "#142943", "#00776D", "#B0461D", "#4A6073"
plt.rcParams.update({"text.color": ink, "axes.labelcolor": gray, "xtick.color": gray,
                     "ytick.color": gray, "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#BBCBD0"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.9), gridspec_kw={"width_ratios":[1.45,1]})
fig.subplots_adjust(left=.077, right=.965, bottom=.19, top=.69, wspace=.28)
fig.text(.032,.902,"A single optical phase constrains the whole spectrum",fontsize=21,weight="bold")
fig.text(.033,.817,"Synthetic motion    /    1.5 Hz drive    ·    2.4 µm peak    ·    1064 nm laser    ·    10⁻⁶ field ratio",color=gray,fontsize=12)
for a in [ax,bx]:
    a.grid(axis="y",color="#E1EAEC")
    a.set_axisbelow(True)
    a.tick_params(length=0,pad=7)
for angle,color,label in [(0,teal,"0°"),(np.pi/2,orange,"90°")]:
    ax.plot(f,r.asd(angle)*1e15,lw=1.6,label=label,color=color)
ax.set(xlim=(10,50),ylim=(0,51),xlabel="Frequency (Hz)",ylabel="Displacement ASD (fm/√Hz)")
ax.legend(frameon=False,ncol=2,loc="upper left")
bx.plot(angles,rms,color=teal,lw=3)
bx.axhline(combined,color=orange,lw=2,ls="--")
bx.text(90,combined+1.25,f"Binwise bound   {combined:.2f} fm",ha="center",color=orange)
bx.text(90,57.4,f"Fixed phase   {min(rms):.2f}–{max(rms):.2f} fm",ha="center",color=teal)
bx.set(xlim=(0,180),ylim=(50,84),xticks=[0,45,90,135,180],xlabel="Static optical phase (degrees)",
       ylabel="10–50 Hz RMS (fm)")
fig.savefig(Path(__file__).with_name("benchmark.png"),dpi=140)
