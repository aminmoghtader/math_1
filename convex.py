"""
بهینه‌سازی محدب: بررسی محدبی، حل با روش‌های مختلف، و کاربرد در ML
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize
import cvxpy as cp
from sklearn.linear_model import LogisticRegression, Lasso
from sklearn.datasets import make_classification, make_regression

np.random.seed(42)


# ============================================================
# بخش ۱: بررسی محدبی یک تابع با ماتریس هسی
# ============================================================

def check_convexity_hessian(f, x, eps=1e-5):
    """
    بررسی محدبی محلی با محاسبه عددی ماتریس هسی.
    اگر همه مقادیر ویژه >= 0 باشند، تابع در نقطه x محدب است.
    """
    n = len(x)
    H = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            # مشتق دوم عددی
            e_i = np.zeros(n); e_i[i] = eps
            e_j = np.zeros(n); e_j[j] = eps
            H[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j)
                       - f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * eps**2)
    eigenvalues = np.linalg.eigvalsh(H)
    is_convex = np.all(eigenvalues >= -1e-6)
    return H, eigenvalues, is_convex


# تابع محدب: f(x) = x1^2 + 2*x2^2
def f_convex(x):
    return x[0]**2 + 2 * x[1]**2

# تابع غیرمحدب: f(x) = x1^2 - x2^2 (زینی)
def f_nonconvex(x):
    return x[0]**2 - x[1]**2


print("=" * 60)
print("بخش ۱: بررسی محدبی با ماتریس هسی")
print("=" * 60)

x_test = np.array([1.0, 1.0])

H1, eig1, conv1 = check_convexity_hessian(f_convex, x_test)
print(f"\nتابع محدب f(x)=x1²+2x2²:")
print(f"  ماتریس هسی:\n{H1}")
print(f"  مقادیر ویژه: {eig1}")
print(f"  محدب است؟ {conv1}")

H2, eig2, conv2 = check_convexity_hessian(f_nonconvex, x_test)
print(f"\nتابع غیرمحدب f(x)=x1²-x2²:")
print(f"  ماتریس هسی:\n{H2}")
print(f"  مقادیر ویژه: {eig2}")
print(f"  محدب است؟ {conv2}")


# ============================================================
# بخش ۲: حل یک مسئله QP با scipy
# ============================================================

print("\n" + "=" * 60)
print("بخش ۲: حل QP با scipy.optimize")
print("=" * 60)

# مسئله: min x1² + 2x2² - 2x1 - 6x2 + 5
# قیود: x1 + x2 <= 2,  x1 >= 0, x2 >= 0
# جواب تحلیلی: x* = (1, 1.5) بدون قید؛ با قید x1+x2<=2 → (0.5, 1.5)

def objective(x):
    return x[0]**2 + 2*x[1]**2 - 2*x[0] - 6*x[1] + 5

def gradient(x):
    return np.array([2*x[0] - 2, 4*x[1] - 6])

constraints = [
    {'type': 'ineq', 'fun': lambda x: 2 - x[0] - x[1]},  # x1+x2 <= 2
]
bounds = [(0, None), (0, None)]  # x1>=0, x2>=0

result = minimize(objective, x0=np.array([0.0, 0.0]),
                  jac=gradient, method='SLSQP',
                  bounds=bounds, constraints=constraints)

print(f"وضعیت: {result.success}")
print(f"جواب بهینه: x* = {result.x}")
print(f"مقدار بهینه: f* = {result.fun:.4f}")


# ============================================================
# بخش ۳: حل با cvxpy (روش حرفه‌ای)
# ============================================================

print("\n" + "=" * 60)
print("بخش ۳: حل همان مسئله با cvxpy")
print("=" * 60)

x = cp.Variable(2)
# ماتریس هسی: diag(2, 4) نیمه‌معین مثبت است → محدب
P = np.array([[2, 0], [0, 4]])
q = np.array([-2, -6])
r = 5

objective_cvx = cp.Minimize(0.5 * cp.quad_form(x, P) + q @ x + r)
constraints_cvx = [cp.sum(x) <= 2, x >= 0]

problem = cp.Problem(objective_cvx, constraints_cvx)
problem.solve()

print(f"وضعیت: {problem.status}")
print(f"جواب بهینه: x* = {x.value}")
print(f"مقدار بهینه: f* = {problem.value:.4f}")


# ============================================================
# بخش ۴: SVM با فرمول‌بندی دوگان محدب (QP)
# ============================================================

print("\n" + "=" * 60)
print("بخش ۴: SVM خطی با حل QP دوگان")
print("=" * 60)

# داده دوبعدی جداپذیر
X, y = make_classification(n_samples=100, n_features=2, n_redundant=0,
                            n_clusters_per_class=1, class_sep=2,
                            random_state=42)
y = 2 * y - 1  # برچسب‌ها: {-1, +1}

n = X.shape[0]
# ماتریس Q: Q_ij = y_i y_j x_i^T x_j
Q = (y[:, None] * y[None, :]) * (X @ X.T)

# متغیر دوگان alpha
alpha = cp.Variable(n)
C = 1.0  # پارامتر تنظیم

# مسئله دوگان: max sum(alpha) - 0.5 * alpha^T Q alpha
# معادل: min 0.5 * alpha^T Q alpha - sum(alpha)
obj = cp.Minimize(0.5 * cp.quad_form(alpha, cp.psd_wrap(Q)) - cp.sum(alpha))
cons = [alpha >= 0, alpha <= C, y @ alpha == 0]

prob_svm = cp.Problem(obj, cons)
prob_svm.solve()

print(f"وضعیت: {prob_svm.status}")
print(f"تعداد بردارهای پشتیبان: {np.sum(alpha.value > 1e-4)}")

# استخراج w و b
sv = alpha.value > 1e-4
w = ((alpha.value * y)[:, None] * X).sum(axis=0)

# b از بردارهای پشتیبان
sv_idx = np.where(sv)[0]
b = np.mean([y[i] - w @ X[i] for i in sv_idx])

print(f"w = {w}")
print(f"b = {b:.4f}")

# دقت روی داده آموزش
y_pred = np.sign(X @ w + b)
acc = np.mean(y_pred == y)
print(f"دقت آموزش: {acc:.4f}")


# ============================================================
# بخش ۵: مقایسه LASSO با cvxpy و sklearn
# ============================================================

print("\n" + "=" * 60)
print("بخش ۵: LASSO با cvxpy و sklearn")
print("=" * 60)

X_reg, y_reg = make_regression(n_samples=100, n_features=20, n_informative=5,
                                noise=5.0, random_state=42)

lam = 1.0  # ضریب تنظیم

# --- cvxpy ---
w_cvx = cp.Variable(X_reg.shape[1])
obj_lasso = cp.Minimize(
    0.5 * cp.sum_squares(y_reg - X_reg @ w_cvx) + lam * cp.norm1(w_cvx)
)
prob_lasso = cp.Problem(obj_lasso)
prob_lasso.solve()

# --- sklearn ---
# sklearn: 1/(2n) * ||y - Xw||^2 + alpha * ||w||_1
# برای معادل‌سازی: alpha_sklearn = lam / n
model = Lasso(alpha=lam / X_reg.shape[0], fit_intercept=False, max_iter=10000)
model.fit(X_reg, y_reg)

print(f"تعداد ضرایب غیرصفر (cvxpy): {np.sum(np.abs(w_cvx.value) > 1e-4)}")
print(f"تعداد ضرایب غیرصفر (sklearn): {np.sum(np.abs(model.coef_) > 1e-4)}")
print(f"اختلاف نرم w: {np.linalg.norm(w_cvx.value - model.coef_):.6f}")


# ============================================================
# بخش ۶: تجسم گرادیان نزولی روی تابع محدب و غیرمحدب
# ============================================================

def gradient_descent(grad, x0, lr=0.1, n_iter=50):
    """گرادیان نزولی ساده، بازگشت مسیر نقاط."""
    x = x0.copy()
    path = [x.copy()]
    for _ in range(n_iter):
        x = x - lr * grad(x)
        path.append(x.copy())
    return np.array(path)


# تابع محدب: f(x) = x1² + 2x2² ، گرادیان: (2x1, 4x2)
grad_convex = lambda x: np.array([2*x[0], 4*x[1]])
path_convex = gradient_descent(grad_convex, np.array([3.0, 2.5]), lr=0.2)

# تابع غیرمحدب: f(x) = x1² - x2² ، گرادیان: (2x1, -2x2)
grad_nonconvex = lambda x: np.array([2*x[0], -2*x[1]])
path_nonconvex = gradient_descent(grad_nonconvex, np.array([3.0, 0.5]), lr=0.1)


# ============================================================
# بخش ۷: رسم نمودارها
# ============================================================

fig, axes = plt.subplots(1, 3, figsize=(16, 5))

# --- نمودار ۱: تابع محدب و مسیر GD ---
ax = axes[0]
xx, yy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-3, 3, 200))
zz = xx**2 + 2 * yy**2
cs = ax.contour(xx, yy, zz, levels=20, cmap='viridis')
ax.plot(path_convex[:, 0], path_convex[:, 1], 'r.-', label='مسیر GD')
ax.plot(0, 0, 'k*', markersize=15, label='جواب بهینه')
ax.set_title('تابع محدب: همگرایی به کمینه جهانی')
ax.set_xlabel('x1'); ax.set_ylabel('x2')
ax.legend(); ax.grid(alpha=0.3)

# --- نمودار ۲: تابع غیرمحدب و مسیر GD ---
ax = axes[1]
zz2 = xx**2 - yy**2
ax.contour(xx, yy, zz2, levels=20, cmap='coolwarm')
ax.plot(path_nonconvex[:, 0], path_nonconvex[:, 1], 'r.-', label='مسیر GD')
ax.set_title('تابع غیرمحدب (زینی): واگرایی/نوسان')
ax.set_xlabel('x1'); ax.set_ylabel('x2')
ax.legend(); ax.grid(alpha=0.3)

# --- نمودار ۳: SVM و بردارهای پشتیبان ---
ax = axes[2]
ax.scatter(X[y == 1, 0], X[y == 1, 1], c='blue', label='کلاس +1', alpha=0.6)
ax.scatter(X[y == -1, 0], X[y == -1, 1], c='red', label='کلاس -1', alpha=0.6)
ax.scatter(X[sv, 0], X[sv, 1], s=150, facecolors='none',
           edgecolors='k', label='بردار پشتیبان')

# مرز تصمیم: w^T x + b = 0
x_line = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
if abs(w[1]) > 1e-6:
    y_line = -(w[0] * x_line + b) / w[1]
    ax.plot(x_line, y_line, 'k-', label='مرز تصمیم')

ax.set_title('SVM خطی با حل QP دوگان')
ax.set_xlabel('x1'); ax.set_ylabel('x2')
ax.legend(); ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('convex_optimization_demo.png', dpi=100, bbox_inches='tight')
plt.show()


# ============================================================
# بخش ۸: بررسی شرایط KKT برای مسئله QP
# ============================================================

print("\n" + "=" * 60)
print("بخش ۸: بررسی شرایط KKT")
print("=" * 60)

# مسئله: min x1²+x2²  s.t.  x1+x2 >= 1
# جواب تحلیلی: x* = (0.5, 0.5) ، lambda = 1
x_kkt = cp.Variable(2)
lam_kkt = cp.Variable()  # ضریب لاگرانژ برای قید نامساوی

obj_kkt = cp.Minimize(cp.sum_squares(x_kkt))
cons_kkt = [cp.sum(x_kkt) >= 1]
prob_kkt = cp.Problem(obj_kkt, cons_kkt)
prob_kkt.solve()

x_star = x_kkt.value
# محاسبه lambda از شرایط KKT: 2x* = lambda * (1,1) → lambda = 2x1* = 1
lambda_star = 2 * x_star[0]

print(f"x* = {x_star}")
print(f"lambda* (تقریبی) = {lambda_star:.4f}")
print(f"ایستایی: 2x* - lambda*(1,1) = {2*x_star - lambda_star*np.array([1,1])}")
print(f"پذیرش دوگان (lambda>=0): {lambda_star >= 0}")
print(f"مکمل بودن: lambda * (x1*+x2* - 1) = "
      f"{lambda_star * (x_star.sum() - 1):.6e}")


# ============================================================
# بخش ۹: مقایسه همگرایی روش‌های مختلف روی یک مسئله محدب
# ============================================================

print("\n" + "=" * 60)
print("بخش ۹: مقایسه همگرایی روش‌ها")
print("=" * 60)

# تابع رزنبورک (غیرمحدب) در برابر تابع درجه دوم (محدب)
def rosenbrock(x):
    return (1 - x[0])**2 + 100 * (x[1] - x[0]**2)**2

def quadratic(x):
    return x[0]**2 + 10 * x[1]**2

methods = ['Nelder-Mead', 'BFGS', 'Powell', 'CG']
print(f"\n{'روش':<15} {'تابع درجه دوم':<20} {'رزنبورک':<20}")
print("-" * 55)
for m in methods:
    r1 = minimize(quadratic, x0=[2.0, 2.0], method=m)
    r2 = minimize(rosenbrock, x0=[-1.0, 1.0], method=m, options={'maxiter': 5000})
    print(f"{m:<15} f*={r1.fun:<14.6e} f*={r2.fun:<14.6e}")