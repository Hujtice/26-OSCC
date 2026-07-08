"""Generate OSCC framework diagram with event-timing annotations (user layout)."""
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Polygon, Circle, FancyArrowPatch

fig, ax = plt.subplots(figsize=(18, 11), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis('off')

# Colors
C_GREY = '#D5D8DC'
C_GREY_BD = '#7F8C8D'
C_YELLOW = '#FEF9E7'
C_YELLOW_BD = '#F39C12'
C_PURPLE = '#F5EEF8'
C_PURPLE_BD = '#8E44AD'
C_BLUE = '#EBF5FB'
C_BLUE_BD = '#2980B9'
C_GREEN = '#82E0AA'
C_RED = '#F1948A'
C_GROUP = '#E67E22'
C_EVT = '#1A5276'


def box(x, y, w, h, fc, ec, lw=1.5, ls='-', r=0.4):
    p = FancyBboxPatch((x, y), w, h, boxstyle=f'round,pad=0.25,rounding_size={r}',
                       facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls)
    ax.add_patch(p)


def arrow(x1, y1, x2, y2, color='black', lw=1.4, ls='-', rad=0.0):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color=color, lw=lw, linestyle=ls,
                                connectionstyle=f'arc3,rad={rad}', mutation_scale=14))


def evt_badge(x, y, num, size=2.2):
    c = Circle((x, y), size, facecolor=C_EVT, edgecolor='white', linewidth=1.2, zorder=10)
    ax.add_patch(c)
    ax.text(x, y, str(num), fontsize=9, color='white', ha='center', va='center',
            weight='bold', zorder=11)


def label(x, y, text, fs=8.5, color='#2C3E50', ha='center', style='normal', weight='normal'):
    ax.text(x, y, text, fontsize=fs, ha=ha, va='center', color=color, style=style, weight=weight)


# ==================== TOP: Encoder, Grouping, Send Queue, Client ====================

box(2, 78, 14, 12, C_GREY, C_GREY_BD)
label(9, 87, 'Encoder', fs=11, weight='bold')
# Frame bars
for i, (c, fid) in enumerate([(C_GREEN, r'$F_n$'), (C_RED, r'$F_{n+1}$')]):
    bx = 4 + i * 5
    ax.add_patch(patches.Rectangle((bx, 80), 3.5, 7, facecolor=c, edgecolor='#566573', lw=1))
    label(bx + 1.75, 83.5, fid, fs=9)

# Packets down from encoder
for px in [5, 6.5, 8, 9.5, 11, 12.5]:
    ax.add_patch(patches.Rectangle((px, 74.5), 0.9, 2.2,
                                   facecolor=C_GREEN if px < 10 else C_RED, edgecolor='none'))
arrow(9, 78, 9, 76.8, lw=1.0)

# Grouping
box(18, 76, 12, 10, C_YELLOW, C_YELLOW_BD)
label(24, 83.5, 'Grouping', fs=10.5, weight='bold')
evt_badge(31.5, 83.5, '2', 1.8)
label(24, 79.5, r'on $\mathcal{R}_{n,k}$ or', fs=8)
label(24, 77.8, 'frame change', fs=8)

# Send Queue
box(34, 74, 38, 14, C_GREY, C_GREY_BD, r=0.8)
label(53, 86.5, 'Send Queue', fs=11, weight='bold')

# Groups in queue
groups = [
    (37, 78.5, 10, C_GREEN, r'$G_{n,k}$', [r'$p_1$', r'$p_2$']),
    (48.5, 78.5, 7, C_GREEN, r'$G_{n,k+1}$', [r'$p_3$']),
    (57.5, 78.5, 10, C_RED, r'$G_{n+1,0}$', [r'$p_1$', r'$p_2$']),
]
for gx, gy, gw, gc, gname, pkts in groups:
    ax.plot([gx, gx + gw], [gy - 0.4, gy - 0.4], color=C_GROUP, lw=1.3, ls='--')
    ax.plot([gx, gx], [gy - 0.4, gy + 5.5], color=C_GROUP, lw=1.3, ls='--')
    ax.plot([gx + gw, gx + gw], [gy - 0.4, gy + 5.5], color=C_GROUP, lw=1.3, ls='--')
    label(gx + gw / 2, gy - 1.2, gname, fs=8.5, color=C_GROUP, weight='bold')
    for j, p in enumerate(pkts):
        ax.add_patch(FancyBboxPatch((gx + 1 + j * 3.2, gy + 1), 2.4, 3.2,
                                    boxstyle='round,pad=0.1', facecolor=gc, edgecolor='#566573', lw=0.8))
        label(gx + 2.2 + j * 3.2, gy + 2.6, p, fs=7.5)

# group-end markers in queue
for gx in [47.2, 56.8]:
    ax.plot([gx, gx], [77.2, 85.5], color=C_PURPLE_BD, lw=1.1, ls=':')
    label(gx, 76.5, 'group-end', fs=6.5, color=C_PURPLE_BD)

arrow(30, 81, 34, 81)
arrow(72, 81, 78, 81)

# Client
box(80, 78, 14, 10, 'white', C_GREY_BD)
label(87, 85, 'Client', fs=11, weight='bold')
ax.add_patch(patches.Rectangle((84, 80), 6, 4.5, facecolor=C_GREY, edgecolor='none'))
tri = Polygon([[86, 81.2], [86, 83.5], [88.2, 82.35]], facecolor='white', edgecolor='none')
ax.add_patch(tri)

# ==================== Transmission Chances & GCC ====================

box(2, 58, 18, 12, C_YELLOW, C_YELLOW_BD)
label(11, 67.5, 'Transmission Chances', fs=10, weight='bold')
label(11, 65.2, 'Calculation', fs=10, weight='bold')
evt_badge(19.5, 67, '1', 1.8)
label(11, 61.5, r'per-packet (on ACK)', fs=8, color=C_EVT)
label(11, 59.5, r'$\mathcal{R}_{n,k}$, $\tau_{n,k}$', fs=9)

box(2, 38, 14, 12, C_GREY, C_GREY_BD)
label(9, 46.5, 'GCC Congestion', fs=10, weight='bold')
label(9, 44.5, 'Controller', fs=10, weight='bold')
label(9, 40.5, r'$B_i^{gcc}$, $g_{trend}$', fs=9)
label(9, 38.8, 'probe ~25ms', fs=7.5, color='#566573')

# ==================== Purple RL Controller ====================

box(22, 30, 48, 38, 'white', C_PURPLE_BD, ls='--', lw=2)
label(46, 66.5, 'Adaptive Aggressiveness Factor Controller', fs=12, weight='bold', color=C_PURPLE_BD)

# State
box(24, 52, 44, 11, 'white', '#BDC3C7', lw=1.2)
label(46, 61, 'State', fs=11, weight='bold')
label(46, 57.8, r'$S_t = (\mathcal{R}_{n,k},\; L_w,\; g_{trend},\; \tau_{n,k})$', fs=10.5)

# Baseline & Actor
box(24, 38, 20, 10, C_PURPLE, C_PURPLE_BD)
label(34, 45.5, 'Calculate Baseline', fs=9.5, weight='bold')
label(34, 42.5, 'Value', fs=9.5, weight='bold')
label(34, 39.5, r'$\mu_{n,k}^{base}$', fs=10)

box(48, 38, 18, 10, C_PURPLE, C_PURPLE_BD)
label(57, 45.5, 'Actor', fs=11, weight='bold')
label(57, 41.5, r'$\mu_{n,k}$', fs=11)

evt_badge(44, 43, '3', 1.8)
label(44, 36.8, 'infer each packet (3)', fs=8, color=C_EVT)

# Reward & Update
box(24, 32, 16, 5.5, C_BLUE, C_BLUE_BD)
label(32, 35.8, 'Reward', fs=10, weight='bold')
label(32, 33.5, r'$r_{n,k}$ (group)', fs=8.5)

box(48, 32, 18, 5.5, C_BLUE, C_BLUE_BD)
label(57, 35.8, 'Update', fs=10, weight='bold')
label(57, 33.5, r'$\theta_{t+1}$', fs=9.5)

evt_badge(42, 34.5, '5', 1.8)
label(42, 31.2, 'when $G_{n,k}$ finalized (5)', fs=7.8, color=C_EVT)

# ==================== Rate shaping & mu to queue ====================

box(74, 52, 16, 10, 'white', '#2C3E50', lw=1.4)
label(82, 59, 'Gain Shaping', fs=10, weight='bold')
label(82, 55.5, r'$R^* += \mu \cdot \Delta B^{gcc}$', fs=9)
label(82, 52.8, r'at end of $G_{n,k}$', fs=8, color='#566573')

evt_badge(91, 57, '4', 1.8)

# multiply node (GCC bw in)
circ = Circle((68, 57), 2.0, facecolor='white', edgecolor='black', lw=1.4)
ax.add_patch(circ)
label(68, 57, r'$\otimes$', fs=11, weight='bold')
label(68, 54, r'$B_i^{gcc}$', fs=8.5)

# ==================== Arrows ====================

# encoder -> grouping, transmission chances
arrow(16, 83, 18, 81)
arrow(9, 74.5, 9, 70, rad=-0.1)
arrow(9, 70, 11, 70)

# grouping -> send queue (already)
# transmission chances -> state
arrow(20, 64, 24, 57.5)
label(21.5, 62, r'$\mathcal{R}_{n,k}$', fs=8.5)

# GCC -> transmission chances & state
arrow(16, 46, 11, 58)
label(14, 53, r'$B_i^{gcc}$', fs=8.5)
arrow(16, 44, 30, 44)
ax.plot([30, 30], [44, 55.5], color='black', lw=1.3)
arrow(30, 55.5, 24, 55.5)
label(27, 56.8, r'$g_{trend}$', fs=8.5)

# encoder path to state (R_n,k)
ax.plot([14, 20], [83, 83], color='black', lw=1.2)
ax.plot([20, 20], [83, 55.5], color='black', lw=1.2)
arrow(20, 55.5, 24, 55.5)
label(21.5, 69, r'$\Re_{n,k}$', fs=8.5)

# state -> baseline -> actor
arrow(46, 52, 34, 48)
arrow(44, 43, 48, 43)

# actor -> gain shaping
arrow(66, 43, 68, 52)
ax.plot([66, 66], [43, 52], color='black', lw=1.2)
arrow(66, 52, 74, 55)
label(70, 50.5, r'$\mu_{n,k}$', fs=9.5, color=C_PURPLE_BD)
label(79, 50, 'group-end commit (4)', fs=8, color=C_EVT, weight='bold')

# gain shaping -> send queue
arrow(82, 62, 53, 74, rad=0.15)
label(70, 70, r'$R^*$', fs=9.5)

# client ACK paths
ax.plot([87, 87], [78, 72], color='black', lw=1.3)
ax.plot([87, 9], [72, 72], color='black', lw=1.3)
arrow(9, 72, 9, 50)
label(50, 73.2, 'ACK', fs=9)

# ACK of G_n,k -> reward
ax.plot([87, 87], [78, 22], color='#1F618D', lw=1.3, ls='-.')
ax.plot([87, 32], [22, 22], color='#1F618D', lw=1.3, ls='-.')
arrow(32, 22, 32, 32, color='#1F618D', ls='-.')
label(62, 23.5, r'ACK of $G_{n,k}$', fs=9, color='#1F618D')

# L_w from ACK to state
ax.plot([50, 50], [72, 58], color='#1F618D', lw=1.0, ls='-.')
arrow(50, 58, 46, 58, color='#1F618D', ls='-.')
label(52, 65, r'$L_w$', fs=8.5, color='#1F618D')

# reward -> update -> actor
arrow(40, 34.5, 48, 34.5, color='#1F618D', ls='-.')
arrow(57, 37.5, 57, 38, color='#CB4335', ls='--', lw=1.6)
ax.plot([57, 57], [37.5, 48], color='#CB4335', ls='--', lw=1.6)
arrow(57, 48, 57, 48, color='#CB4335', ls='--')  # placeholder
ax.annotate('', xy=(57, 48), xytext=(57, 37.5),
            arrowprops=dict(arrowstyle='->', color='#CB4335', lw=1.6, linestyle='--', mutation_scale=14))

# send queue -> client
arrow(72, 81, 80, 81)

# ==================== Bottom timeline ====================

box(2, 2, 92, 8, '#F8F9F9', '#BDC3C7', ls='--', lw=1.0)
label(5, 8.2, 'Event timeline', fs=9.5, weight='bold', ha='left')
ax.plot([10, 92], [5.5, 5.5], color='#566573', lw=1.2)
label(12, 6.8, r'Frame $n$', fs=8.5, ha='left')
ax.plot([14, 38], [6.2, 6.2], color=C_GROUP, lw=4, solid_capstyle='butt')
label(26, 7.5, r'$G_{n,k}$', fs=8, color=C_GROUP)
ax.plot([40, 52], [6.2, 6.2], color=C_GROUP, lw=4, solid_capstyle='butt')
label(46, 7.5, r'$G_{n,k+1}$', fs=8, color=C_GROUP)

for x, evts in [(18, '1,2,3'), (22, '1,2,3'), (30, '1,2,3'), (44, '1,2,3'), (48, '4,5')]:
    ax.plot([x, x], [4.8, 6.2], color='#AAB7B8', lw=0.8, ls=':')
label(20, 4.2, 'per-packet: 1,2,3', fs=7.5, color=C_EVT)
ax.plot([48, 48], [4.5, 7.0], color=C_PURPLE_BD, lw=1.2, ls=':')
label(48, 3.5, '4,5 group-end', fs=7.5, color=C_PURPLE_BD)

# ==================== Legend ====================

box(78, 2, 20, 8, 'white', '#BDC3C7', ls='--')
label(79, 8.2, 'Legend', fs=9, weight='bold', ha='left')
ax.plot([79, 83], [6.8, 6.8], color='black', lw=1.3)
label(84, 6.8, 'Data / control flow', fs=7.5, ha='left')
ax.plot([79, 83], [5.5, 5.5], color='#1F618D', lw=1.3, ls='-.')
label(84, 5.5, 'Feedback / reward', fs=7.5, ha='left')
ax.plot([79, 83], [4.2, 4.2], color='#CB4335', lw=1.3, ls='--')
label(84, 4.2, 'Policy update', fs=7.5, ha='left')
c0 = Circle((81, 2.9), 1.0, facecolor=C_EVT, edgecolor='white', lw=0.8)
ax.add_patch(c0)
label(84, 2.9, 'Event trigger (1-5)', fs=7.5, ha='left')

# Event table (compact)
box(2, 12, 18, 14, 'white', C_EVT, lw=1.2)
label(11, 24.5, 'Event triggers', fs=9.5, weight='bold', color=C_EVT)
events = [
    ('1', r'$\mathcal{R}_{n,k}$, $\tau_{n,k}$: per-packet on ACK'),
    ('2', r'Grouping $G_{n,k}$: on $\mathcal{R}$ or frame change'),
    ('3', r'$\mu_{n,k}$ inference: each packet ($S_t$ refresh)'),
    ('4', r'Rate shaping: group-end commit'),
    ('5', r'$\theta$ update: when $G_{n,k}$ finalized'),
]
for i, (num, txt) in enumerate(events):
    label(3.5, 22 - i * 2.2, num, fs=9, weight='bold', color=C_EVT, ha='center')
    label(11, 22 - i * 2.2, txt, fs=7.5, ha='center')

plt.tight_layout()
png = 'oscc_framework_timing.png'
svg = 'oscc_framework_timing.svg'
plt.savefig(png, bbox_inches='tight', dpi=300)
plt.savefig(svg, bbox_inches='tight')
print(f'Saved: {png}, {svg}')
plt.close()
