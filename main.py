import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds

# TASK 1

def svd_custom(A):
    A = np.asarray(A, dtype=float)
    m, n = A.shape
    k = min(m, n)

    eigvals, V = np.linalg.eigh(A.T @ A)
    order = np.argsort(eigvals)[::-1]
    eigvals = eigvals[order]
    V = V[:, order]

    s = np.sqrt(np.clip(eigvals, 0, None))
    eps = max(m, n) * np.finfo(float).eps * max(eigvals[0], 1e-300)
    r = min(int(np.sum(eigvals > eps)), k)

    U = np.zeros((m, m))

    for i in range(r):
        
        U[:, i] = A @ V[:, i] / s[i]

    col = r
    for j in range(m):

        if col == m:
            break

        v = np.zeros(m)
        v[j] = 1.0

        for _ in range(2):
            v -= U[:, :col] @ (U[:, :col].T @ v)
        nrm = np.linalg.norm(v)
        if nrm > 1e-8:
            U[:, col] = v / nrm
            col += 1

    Sigma = np.zeros((m, n))
    Sigma[:k, :k] = np.diag(s[:k])
    return U, Sigma, V.T


def check(A):
    U, S, Vt = svd_custom(A)
    print(A.shape,
          "reconstruction:", np.allclose(U @ S @ Vt, A),
          "| U orthogonal:", np.allclose(U.T @ U, np.eye(U.shape[0])),
          "| V orthogonal:", np.allclose(Vt @ Vt.T, np.eye(Vt.shape[0])),
          "| max err:", np.abs(U @ S @ Vt - A).max())

rng = np.random.default_rng(0)
check(rng.normal(size=(5, 3)))

check(rng.normal(size=(3, 5)))

check(rng.normal(size=(6, 6)))

check(np.array([[1, 2, 3], [2, 4, 6], [1, 0, 1]]))



# TASK 2 Part 1

df = pd.read_csv('ratings.csv')

print(df.shape, df['userId'].nunique(), df['movieId'].nunique())
print(df['rating'].describe())

ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')
print(ratings_matrix.shape)

ratings_matrix = ratings_matrix.dropna(thresh=200, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=100, axis=1)
print(ratings_matrix.shape)

def reduce(matrix, fill_value, k=3):
    R = matrix.fillna(fill_value).values
    means = R.mean(axis=1)
    R_demeaned = R - means.reshape(-1, 1)
    U, sigma, Vt = svds(R_demeaned, k=k)
    return U, sigma, Vt, means

U, sigma, Vt, user_means = reduce(ratings_matrix, 2.5, k=3)
V = Vt.T

print(pd.DataFrame(U).head(10))
print(pd.DataFrame(V).head(10))

def scatter3d(points, title, n=20):
    pts = points[:n]
    fig = plt.figure(figsize=(8, 7))
    ax = fig.add_subplot(projection='3d')
    ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], c=np.arange(len(pts)), cmap='viridis', s=50)
    for i, p in enumerate(pts):
        ax.text(p[0], p[1], p[2], str(i))
    ax.set_title(title)
    plt.show()

scatter3d(U, 'Users')
scatter3d(V, 'Films')

for fill in [0, 2.5, ratings_matrix.stack().mean()]:
    U_f, s_f, Vt_f, m_f = reduce(ratings_matrix, fill, k=3)
    print(f"fill={fill:.2f}", "sigma:", np.round(s_f, 2))
    scatter3d(U_f, f'Users, fill={fill:.2f}')




#  TASK 2 Part 2

movies = pd.read_csv('movies.csv')

ratings_matrix = df.pivot(index='userId', columns='movieId', values='rating')
ratings_matrix = ratings_matrix.dropna(thresh=20, axis=0)
ratings_matrix = ratings_matrix.dropna(thresh=30, axis=1)
print(ratings_matrix.shape)

known_mask = ratings_matrix.notna().values
R_orig = ratings_matrix.values

R = ratings_matrix.fillna(2.5).values
user_ratings_mean = R.mean(axis=1)
R_demeaned = R - user_ratings_mean.reshape(-1, 1)

def predict(k):
    U, sigma, Vt = svds(R_demeaned, k=k)
    return U @ np.diag(sigma) @ Vt + user_ratings_mean.reshape(-1, 1)

results = []
for k in [2, 5, 10, 20, 50, 100]:
    pred = predict(k)
    err = pred[known_mask] - R_orig[known_mask]
    results.append({
        'k': k,
        'MAE': np.abs(err).mean(),
        'RMSE': np.sqrt((err ** 2).mean()),
        'pred_mean_on_unknown': pred[~known_mask].mean(),
        'pred_std_on_unknown': pred[~known_mask].std()
    })
print(pd.DataFrame(results))

k = 20
all_user_predicted_ratings = predict(k)
preds_df = pd.DataFrame(all_user_predicted_ratings,
                        columns=ratings_matrix.columns,
                        index=ratings_matrix.index)

only_predicted = preds_df.where(ratings_matrix.isna())

def recommend(user_id, n=10):
    top = only_predicted.loc[user_id].dropna().sort_values(ascending=False).head(n)
    ids = top.index.tolist()
    info = movies.set_index('movieId').loc[ids, ['title', 'genres']].reset_index()
    info['predicted_rating'] = top.values
    return ids, info

ids, table = recommend(1)
print(ids)
print(table.to_string())

for uid in only_predicted.index[:5]:
    _, t = recommend(uid)
    print(f"\nUser {uid}")
    print(t[['title', 'genres']].to_string())