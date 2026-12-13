import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei"]
plt.rcParams["axes.unicode_minus"] = False

# 定义两个损失函数：扁椭圆（未缩放）、圆形（缩放后）
def loss_ellipse(w1, w2):
    return 10 * w1**2 + w2**2   # 尺度差异大，椭圆很扁

def loss_circle(w1, w2):
    return w1**2 + w2**2        # 尺度一致，圆形

def grad_ellipse(w):
    return np.array([20 * w[0], 2 * w[1]])

def grad_circle(w):
    return np.array([2 * w[0], 2 * w[1]])

def gd_path(grad_func, start, lr, steps=30):
    p = np.array(start, dtype=float)
    path = [p.copy()]
    for _ in range(steps):
        p = p - lr * grad_func(p)
        path.append(p.copy())
    return np.array(path)

# 生成网格等高线
w1, w2 = np.meshgrid(np.linspace(-3,3,100), np.linspace(-3,3,100))

path_ellipse = gd_path(grad_ellipse, start=[2.5, 2.0], lr=0.08)
path_circle  = gd_path(grad_circle,  start=[2.5, 2.0], lr=0.08)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12,5))

ax1.contour(w1, w2, loss_ellipse(w1,w2), levels=25)
ax1.plot(path_ellipse[:,0], path_ellipse[:,1], 'r-o', markersize=3, label="梯度下降路径")
ax1.set_title("未缩放：扁椭圆，锯齿震荡")
ax1.set_aspect("equal")
ax1.legend()
ax1.grid(alpha=0.3)

ax2.contour(w1, w2, loss_circle(w1,w2), levels=25)
ax2.plot(path_circle[:,0], path_circle[:,1], 'r-o', markersize=3, label="梯度下降路径")
ax2.set_title("缩放后：近圆形，直达最低点")
ax2.set_aspect("equal")
ax2.legend()
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.show()
