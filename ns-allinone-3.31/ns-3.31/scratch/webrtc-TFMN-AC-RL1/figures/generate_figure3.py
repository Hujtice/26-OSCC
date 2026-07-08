import matplotlib.pyplot as plt
import matplotlib.patches as patches

# 高分辨率画布（略增高以容纳 Rt 组条带与时间轴）
fig, ax = plt.subplots(figsize=(16, 11), dpi=300)
ax.set_xlim(0, 100)
ax.set_ylim(0, 102)
ax.axis('off')

# 配色
c_purple_bg = '#F9F6FC'
c_purple_border = '#8E44AD'
c_yellow_bg = '#FEF9E7'
c_yellow_border = '#F39C12'
c_grey_bg = '#EAEDED'
c_grey_border = '#7F8C8D'
c_blue_bg = '#EBF5FB'
c_blue_border = '#2980B9'
c_dark_bg = '#2C3E50'
c_red_arrow = '#CB4335'
c_group_bg = '#FDF2E9'
c_group_border = '#E67E22'
c_timeline_bg = '#F8F9F9'


def draw_box(ax, x, y, w, h, bg_color, border_color, linestyle='-', border_width=1.5):
    rect = patches.FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0.3",
        facecolor=bg_color, edgecolor=border_color,
        linewidth=border_width, linestyle=linestyle, mutation_scale=1,
    )
    ax.add_patch(rect)


def draw_arrow(ax, start, end, color='black', linestyle='-', lw=1.5):
    ax.annotate(
        '', xy=end, xytext=start,
        arrowprops=dict(arrowstyle='->', color=color, lw=lw, linestyle=linestyle, mutation_scale=15),
    )


# ==================== 核心控制器 ====================

draw_box(ax, 20, 28, 58, 70, '#FFF', c_purple_border, linestyle='--', border_width=2)
ax.text(49, 96.5, 'Adaptive Aggressiveness Factor Controller', fontsize=16, weight='bold',
        color=c_purple_border, ha='center')

# (1) State Space
draw_box(ax, 22, 66, 54, 27, '#FFF', '#BDC3C7', border_width=1.2)
ax.text(49, 90.5, '(1) State Space', fontsize=13, weight='bold', ha='center')
state_texts = [
    r'Transmission Chances ($\mathcal{R}_{n,k}$)',
    r'Short-term burst packet loss rate ($L_b$)',
    r'Queueing delay EMA ($D_{ema}$)',
    r'GCC sliding window packet loss rate ($L_w$)',
    r'Trend of GCC bw ($g_{trend}$)',
    r'Frame playback remaining time urgency ($\tau$)',
    r'Constant bias term ($1$)',
]
for i, txt in enumerate(state_texts):
    y = 86 - i * 3.1
    ax.text(23, y, txt, fontsize=10.2, va='center')
    ax.plot([50, 52], [y, 77], color='#7F8C8D', linewidth=0.8)

draw_box(ax, 53, 69, 21, 18, '#FFF', '#BDC3C7')
ax.text(63.5, 84, 'State vector', fontsize=11, weight='bold', ha='center')
vector_latex = (
    r'$s_t = \left[ \frac{\mathcal{R}_{n,k}}{\mathcal{R}_{max}}, D_{ema}, L_w, L_b, \right.$'
    + '\n'
    + r'$\left. g_{trend}, \tau, 1 \right]^T$'
)
ax.text(63.5, 75.5, vector_latex, fontsize=10.5, ha='center', va='center')

# (3) Linear Actor
draw_box(ax, 22, 48, 25, 14, c_purple_bg, c_purple_border)
ax.text(34.5, 59.5, r'(3) Linear Actor $\pi_\theta$', fontsize=12, weight='bold', ha='center')
ax.text(34.5, 55.5, r'$\mu_{act} = \mu_{min} + (\mu_{max}-\mu_{min})\cdot\sigma(w^T s)$', fontsize=9.8, ha='center')
ax.text(34.5, 52.2, r'bias $b_{up} = \mu_{act} - 1$', fontsize=10, ha='center')
ax.text(34.5, 49.2, r'bias $b_{down} = \max(0, 1 - \mu_{act})$', fontsize=10, ha='center')

# (2) Analytic Gain Controller
draw_box(ax, 49, 48, 27, 14, c_purple_bg, c_purple_border)
ax.text(62.5, 59.5, '(2) Analytic Gain controller', fontsize=12, weight='bold', ha='center')
ax.text(62.5, 55.8, 'Calculate Analytic Gain', fontsize=10.5, ha='center')
ax.text(
    62.5, 51.5,
    r'$(\mu_{\uparrow}^{base}, \mu_{\downarrow}^{base}) = f_{ana}(\mathcal{R}_{n,k}, L_w, L_b, g_{trend}, U, \tau)$',
    fontsize=9.3, ha='center',
)

# Security and Smoothing Layer（b_down 为减号，与代码一致）
draw_box(ax, 39, 30, 26, 15, c_purple_bg, c_purple_border)
ax.text(52, 42.5, 'Security and Smoothing Layer', fontsize=11, weight='bold', ha='center')
ax.text(52, 39.5, r'$\mu_{\uparrow} = \mu_{\uparrow}^{base} + b_{up}$', fontsize=10.2, ha='center')
ax.text(52, 36.5, r'$\mu_{\downarrow} = \mu_{\downarrow}^{base} - b_{down}$', fontsize=10.2, ha='center')
ax.text(52, 33.2, r'group-end commit $(\mu_{\uparrow}, \mu_{\downarrow})_{n,k}$', fontsize=9.5,
        ha='center', style='italic', color='#6C3483')

# Transmission Chances
draw_box(ax, 1, 77, 17, 17, c_yellow_bg, c_yellow_border)
ax.text(9.5, 90.5, 'Transmission\nChances Calculation', fontsize=11.5, weight='bold', ha='center')
ax.text(9.5, 82.5, r'$\mathcal{R}_{n,k} = f(t_{n,j}^{remain}, d_{n,j}, B_i^{gcc})$', fontsize=9.3, ha='center')
ax.text(9.5, 79.2, r'same frame $n$ + same $\mathcal{R}_{n,k}$', fontsize=8.8, ha='center', color='#7D6608')
ax.text(9.5, 77.0, r'$\Rightarrow$ Rt group $G_{n,k}$', fontsize=9.2, ha='center', weight='bold', color='#7D6608')

# GCC
draw_box(ax, 1, 44, 12, 16, c_grey_bg, c_grey_border)
ax.text(7, 54, 'GCC Congestion\nController', fontsize=11.5, weight='bold', ha='center')
ax.text(7, 46.5, r'probe $\sim$25ms', fontsize=8.5, ha='center', color='#566573')

# (4) Reward
draw_box(ax, 21, 6, 16, 9, c_blue_bg, c_blue_border)
ax.text(29, 12.2, '(4) Reward', fontsize=11, weight='bold', ha='center')
ax.text(29, 8.3, r'$r_{n,k} = r_{n,k}^{pkt} + \lambda \cdot r_{term}$', fontsize=10, ha='center')
ax.text(29, 6.8, r'(group-level)', fontsize=8.5, ha='center', color='#1F618D')

# (5) Policy Gradient
draw_box(ax, 41, 6, 14, 9, c_blue_bg, c_blue_border)
ax.text(48, 12.2, '(5) Policy Gradient Update', fontsize=10.5, weight='bold', ha='center')
ax.text(48, 8.3, r'$\theta_{t+1}$', fontsize=11, ha='center')

# ==================== Rt 组条带（核心新增） ====================

draw_box(ax, 66, 48, 22, 14, c_group_bg, c_group_border, linestyle='--', border_width=1.8)
ax.text(77, 60.5, r'Rt Packet Groups in Frame $n$', fontsize=10.5, weight='bold',
        ha='center', color=c_group_border)

# Group k
group1_x, group1_y = 68.5, 52.5
for i, label in enumerate([r'$p_1$', r'$p_2$']):
    pkt = patches.FancyBboxPatch(
        (group1_x + i * 3.6, group1_y), 3.0, 3.5,
        boxstyle='round,pad=0.15', facecolor='#FDEBD0', edgecolor=c_group_border, linewidth=1.2,
    )
    ax.add_patch(pkt)
    ax.text(group1_x + i * 3.6 + 1.5, group1_y + 1.75, label, fontsize=9, ha='center', va='center')
ax.plot([68.0, 75.8], [52.0, 52.0], color=c_group_border, linewidth=1.5, linestyle='--')
ax.plot([68.0, 68.0], [52.0, 56.2], color=c_group_border, linewidth=1.5, linestyle='--')
ax.plot([75.8, 75.8], [52.0, 56.2], color=c_group_border, linewidth=1.5, linestyle='--')
ax.text(71.9, 51.0, r'$G_{n,k}$', fontsize=9.5, ha='center', weight='bold', color=c_group_border)
ax.text(71.9, 49.5, r'$\mathcal{R}_{n,k}$', fontsize=8.5, ha='center', color='#784212')

# Group k+1
group2_x = 78.5
pkt3 = patches.FancyBboxPatch(
    (group2_x, group1_y), 3.0, 3.5,
    boxstyle='round,pad=0.15', facecolor='#FDEBD0', edgecolor=c_group_border, linewidth=1.2,
)
ax.add_patch(pkt3)
ax.text(group2_x + 1.5, group1_y + 1.75, r'$p_3$', fontsize=9, ha='center', va='center')
ax.plot([78.0, 82.3], [52.0, 52.0], color=c_group_border, linewidth=1.5, linestyle='--')
ax.plot([78.0, 78.0], [52.0, 56.2], color=c_group_border, linewidth=1.5, linestyle='--')
ax.plot([82.3, 82.3], [52.0, 56.2], color=c_group_border, linewidth=1.5, linestyle='--')
ax.text(80.15, 51.0, r'$G_{n,k+1}$', fontsize=9, ha='center', weight='bold', color=c_group_border)

# group-end trigger
ax.plot([76.2, 76.2], [48.5, 56.5], color=c_group_border, linewidth=1.2, linestyle=':')
ax.text(76.2, 47.8, 'group-end', fontsize=7.5, ha='center', color=c_group_border, rotation=90)

# ==================== 增益整形 + Receiver ====================

draw_box(ax, 66, 33, 14, 10, '#FFF', '#2C3E50', border_width=1.5)
ax.text(73, 40.5, 'Gain Shaping', fontsize=10.5, weight='bold', ha='center')
ax.text(73, 37.2, r'$R^{target} += \mu_{\uparrow/\downarrow} \cdot \Delta B^{gcc}$', fontsize=9.5,
        ha='center')
ax.text(73, 34.5, r'at end of $G_{n,k}$', fontsize=8.5, ha='center', color='#566573')

draw_box(ax, 87, 33, 11, 16, c_dark_bg, '#1C2833')
ax.text(92.5, 46, 'Client /\nReceiver', fontsize=10.5, weight='bold', color='#FFF', ha='center')
play_bg = patches.Rectangle((89.5, 36), 6, 7, facecolor='#566573', edgecolor='none')
ax.add_patch(play_bg)
play_triangle = patches.Polygon([[91.5, 38], [91.5, 41.5], [94, 39.75]], facecolor='#FFF', edgecolor='none')
ax.add_patch(play_triangle)
ax.text(92.5, 34.5, r'send burst in $G_{n,k}$', fontsize=8, ha='center', color='#FFF')

# ==================== 时间尺度条（底部） ====================

draw_box(ax, 20, 0.5, 72, 4.2, c_timeline_bg, '#BDC3C7', linestyle='--', border_width=1.0)
ax.text(21, 3.6, 'Time scale', fontsize=9, weight='bold', va='center')
ax.plot([30, 90], [2.2, 2.2], color='#566573', linewidth=1.2)
ax.text(30, 1.2, 'Frame $n$ (~33ms)', fontsize=8, color='#566573')
ax.plot([32, 50], [2.6, 2.6], color=c_group_border, linewidth=3, solid_capstyle='butt')
ax.text(41, 3.5, r'$G_{n,k}$', fontsize=8, ha='center', color=c_group_border)
ax.plot([52, 62], [2.6, 2.6], color=c_group_border, linewidth=3, solid_capstyle='butt')
ax.text(57, 3.5, r'$G_{n,k+1}$', fontsize=8, ha='center', color=c_group_border)
for x in [36, 44, 52, 60, 68, 76]:
    ax.plot([x, x], [1.8, 2.6], color=c_grey_border, linewidth=0.8, linestyle=':')
ax.text(68, 1.2, 'GCC probe ~25ms', fontsize=8, color=c_grey_border)
ax.plot([74, 74], [1.5, 3.2], color=c_purple_border, linewidth=1.2, linestyle=':')
ax.text(74, 3.8, r'$\mu$ commit', fontsize=7.5, ha='center', color=c_purple_border)

# ==================== 连线 ====================

draw_arrow(ax, (18, 85), (20, 85))
draw_arrow(ax, (8, 77), (8, 62))
draw_arrow(ax, (13, 54), (20, 54))
ax.text(16.2, 55.5, r'$B_i^{gcc}$', fontsize=9.5, ha='center')
draw_arrow(ax, (13, 48), (20, 48))
ax.text(16.2, 46.5, 'loss, delay\nsignals', fontsize=9, ha='center')

draw_arrow(ax, (34.5, 48), (34.5, 41))
ax.plot([34.5, 39], [41, 41], color='black', linewidth=1.5)
draw_arrow(ax, (62.5, 48), (62.5, 45))
ax.plot([62.5, 56], [45, 45], color='black', linewidth=1.5)

# μ 指向 Rt 组（作用范围）
draw_arrow(ax, (65, 37.5), (66, 52))
ax.text(62.5, 44.5, r'$(\mu_{\uparrow}, \mu_{\downarrow})_{n,k}$', fontsize=9.5, ha='center', color=c_purple_border)

# Transmission Chances → Rt 组
draw_arrow(ax, (18, 80), (66, 58), color=c_group_border, linestyle='--', lw=1.2)
ax.text(40, 72, r'define $G_{n,k}$', fontsize=9, ha='center', color=c_group_border)

# GCC ΔB → Gain Shaping
draw_arrow(ax, (13, 46), (66, 38))
ax.text(36, 40, r'$\Delta B^{gcc}$', fontsize=10, ha='center')

# Rt 组 → Gain Shaping（组末触发）
draw_arrow(ax, (77, 48), (77, 43))
ax.text(79.5, 45.5, 'trigger', fontsize=8, color=c_group_border)

# Gain Shaping → Receiver
draw_arrow(ax, (80, 38), (87, 38))
ax.text(83.5, 39.5, r'$R^{target}$', fontsize=9.5, ha='center')

# ACK 回路
ax.plot([92.5, 92.5], [33, 17], color='black', linewidth=1.5)
draw_arrow(ax, (92.5, 17), (60, 17))
ax.text(76, 18.2, 'ACKs', fontsize=10, ha='center')
ax.plot([60, 60], [17, 10.5], color='black', linewidth=1.5)
draw_arrow(ax, (60, 10.5), (55, 10.5))
ax.plot([60, 7], [17, 17], color='black', linewidth=1.5)
draw_arrow(ax, (7, 17), (7, 44))

# Rt 组 → Reward（组级奖励）
ax.plot([71, 71], [48, 22], color='#1F618D', linestyle='-.', linewidth=1.5)
ax.plot([71, 29], [22, 22], color='#1F618D', linestyle='-.', linewidth=1.5)
draw_arrow(ax, (29, 22), (29, 15), color='#1F618D', linestyle='-.', lw=1.5)
ax.text(50, 23.2, r'group reward $r_{n,k}$', fontsize=9, ha='center', color='#1F618D')

# (4) -> (5)
draw_arrow(ax, (37, 10.5), (41, 10.5), color='#1F618D', linestyle='-.', lw=1.5)
ax.plot([7, 7], [17, 11], color='#1F618D', linestyle='-.', linewidth=1.5)
draw_arrow(ax, (7, 11), (21, 11), color='#1F618D', linestyle='-.', lw=1.5)

# (5) -> (3) 红虚线
ax.plot([48, 48], [15, 22], color=c_red_arrow, linestyle='--', linewidth=1.8)
ax.plot([48, 34.5], [22, 22], color=c_red_arrow, linestyle='--', linewidth=1.8)
draw_arrow(ax, (34.5, 48), (34.5, 22), color=c_red_arrow, linestyle='--', lw=1.8)

# ==================== 图例 ====================

draw_box(ax, 81, 78, 18, 20, '#FFF', '#BDC3C7', linestyle='--')
ax.plot([82, 86], [94, 94], color='black', linewidth=1.5)
ax.text(87, 94, 'Data flow', fontsize=9.5, va='center')
ax.plot([82, 86], [88.5, 88.5], color=c_red_arrow, linestyle='--', linewidth=1.8)
ax.text(87, 88.5, 'Parameter update', fontsize=9.5, va='center')
ax.plot([82, 86], [83, 83], color='#1F618D', linestyle='-.', linewidth=1.5)
ax.text(87, 83, 'Reward signal', fontsize=9.5, va='center')
ax.plot([82, 86], [77.5, 77.5], color=c_group_border, linestyle='--', linewidth=1.5)
ax.text(87, 77.5, 'Rt group boundary', fontsize=9.5, va='center')

# 下标说明
ax.text(
    49, 26.5,
    r'$n$: frame index;  $k$: Rt-group index within frame $n$;  $\mu_{n,k}$ acts on packet group $G_{n,k}$',
    fontsize=9, ha='center', color='#566573', style='italic',
)

# ==================== 输出 ====================

plt.tight_layout()
png_path = 'oscc_framework_figure3_grouped.png'
svg_path = 'oscc_framework_figure3_grouped.svg'
plt.savefig(png_path, bbox_inches='tight', dpi=300)
plt.savefig(svg_path, bbox_inches='tight')
print(f'Saved: {png_path}, {svg_path}')
plt.close()
