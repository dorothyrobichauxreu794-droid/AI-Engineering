import numpy as np
import matplotlib.pyplot as plt

# 让图表正常显示中文和负号
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

M = np.array([[3.0, 1.0],
              [1.0, 3.0]])

# 求特征值、特征向量
lam, V = np.linalg.eigh(M)
# eigh 默认从小到大，调换顺序方便看图
lam = lam[::-1]
V = V[:, ::-1]

# 单位圆上采样点
theta = np.linspace(0, 2 * np.pi, 200)
circle = np.stack([np.cos(theta), np.sin(theta)], axis=0)
ellipse = M @ circle

fig, ax = plt.subplots(figsize=(6, 6))
ax.plot(circle[0, :], circle[1, :], 'k--', label="单位圆")
ax.plot(ellipse[0, :], ellipse[1, :], 'b-', label="变换后的椭圆")

# 画两个特征方向（主轴）
for i in range(2):
    v = V[:, i]
    scale = lam[i]
    ax.arrow(0, 0, v[0] * scale, v[1] * scale,
             width=0.03, head_width=0.1, color="orange",
             label=f"主轴 λ={lam[i]:.0f}")

ax.set_aspect("equal")
ax.grid(True, alpha=0.3)
ax.legend()
ax.set_title("M 把单位圆拉伸成椭圆")
plt.show()