from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import pandas as pd
import numpy as np
import json
import os

app = FastAPI(title="GitHub Analytics ML Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Load semua model saat startup ─────────────────────────────
BASE = os.path.join(os.path.dirname(__file__), "..", "models")

model1  = joblib.load(os.path.join(BASE, "model1", "model.pkl"))
scaler1 = joblib.load(os.path.join(BASE, "model1", "scaler.pkl"))

model2  = joblib.load(os.path.join(BASE, "model2", "model.pkl"))
scaler2 = joblib.load(os.path.join(BASE, "model2", "scaler.pkl"))

model3  = joblib.load(os.path.join(BASE, "model3", "model.pkl"))
scaler3 = joblib.load(os.path.join(BASE, "model3", "scaler.pkl"))
kmeans  = joblib.load(os.path.join(BASE, "model3", "kmeans.pkl"))

with open(os.path.join(BASE, "model1", "metadata.json")) as f:
    meta1 = json.load(f)
with open(os.path.join(BASE, "model2", "metadata.json")) as f:
    meta2 = json.load(f)
with open(os.path.join(BASE, "model3", "metadata.json")) as f:
    meta3 = json.load(f)

print("✅ Semua model berhasil dimuat!")

# ── Helper functions ───────────────────────────────────────────
def compute_health_score(row: dict) -> dict:
    # Community health (30%)
    community = (
        row['has_readme']       * 0.40 +
        row['has_license']      * 0.25 +
        row['has_contributing'] * 0.20 +
        row['has_description']  * 0.10 +
        row['has_coc']          * 0.05
    ) * 100

    # Popularity (25%)
    star_score = min(np.log1p(row['stars']) / np.log1p(5000) * 100, 100)
    fork_score = min(np.log1p(row['forks_count']) / np.log1p(1000) * 100, 100)
    popularity = star_score * 0.6 + fork_score * 0.4

    # Issue management (25%)
    close_time_score = max(100 - (row['avg_issue_close_time'] / 720) * 100, 0)
    issue_score = close_time_score

    # Velocity stability (20%)
    velocity_score = max(100 - row['velocity_stability'] * 10, 0)
    velocity_score = min(velocity_score, 100)

    health = (
        community      * 0.30 +
        popularity     * 0.25 +
        issue_score    * 0.25 +
        velocity_score * 0.20
    )

    return {
        'community_score' : round(community, 2),
        'popularity_score': round(popularity, 2),
        'issue_score'     : round(issue_score, 2),
        'velocity_score'  : round(velocity_score, 2),
        'health_score'    : round(health, 2),
    }


def get_grade(score: float) -> tuple:
    if score >= 75:   return "A", "Excellent"
    elif score >= 60: return "B", "Good"
    elif score >= 45: return "C", "Fair"
    elif score >= 30: return "D", "Poor"
    else:             return "E", "Critical"


def productivity_recommendation(label: str, data: dict) -> str:
    if label == "ACTIVE":
        return "Repository aktif dan konsisten, pertahankan ritme ini!"
    else:
        if data["commit_frequency"] == 0:
            return "Tidak ada commit dalam setahun terakhir, pertimbangkan untuk melanjutkan atau mengarsipkan repo ini"
        elif data["active_days_ratio"] < 0.1:
            return "Aktivitas sangat jarang, coba jadwalkan sesi coding rutin minimal seminggu sekali"
        else:
            return "Repository mulai tidak aktif, tingkatkan frekuensi commit untuk kembali ke status ACTIVE"


def health_recommendations(scores: dict) -> list:
    recs = []
    if scores['community_score'] < 60:
        recs.append("Lengkapi dokumentasi repo: README, LICENSE, CONTRIBUTING.md, dan deskripsi")
    if scores['popularity_score'] < 40:
        recs.append("Tingkatkan visibilitas repo melalui dokumentasi yang baik dan promosi")
    if scores['issue_score'] < 50:
        recs.append("Percepat penanganan issues yang terbuka")
    if scores['velocity_score'] < 50:
        recs.append("Stabilkan ritme development dengan commit yang lebih konsisten")
    if not recs:
        recs.append("Repo dalam kondisi sehat, pertahankan kualitas kontribusi!")
    return recs


def contributor_recommendation(status: str, data: dict) -> str:
    if status == "ACTIVE":
        return "Kontribusimu konsisten dan signifikan, pertahankan pola kerja ini!"
    elif status == "MODERATE":
        return "Kamu berkontribusi sesekali, coba tingkatkan frekuensi commit untuk jadi kontributor aktif"
    else:
        return "Belum banyak kontribusi terdeteksi, mulai dengan membuka issue atau submit PR kecil"


# ── Input schemas ──────────────────────────────────────────────
class ProductivityInput(BaseModel):
    # 9 fitur model 1
    commit_frequency:     float
    active_days_ratio:    float
    activity_consistency: float
    commit_trend:         float
    issue_close_ratio:    float
    total_issues:         float
    pr_merge_ratio:       float
    merged_pr_count:      float
    repo_age_days:        float


class HealthInput(BaseModel):
    # 10 fitur model 2
    velocity_stability:   float
    has_readme:           int
    has_contributing:     int
    has_coc:              int
    has_license:          int
    has_description:      int
    stars:                float
    forks_count:          float
    open_issues_count:    float
    avg_issue_close_time: float


class ContributorInput(BaseModel):
    # 4 fitur model 3
    commit_count:     float
    contribution_pct: float
    active_weeks:     float
    active_ratio:     float


# ── Endpoints ──────────────────────────────────────────────────
@app.get("/")
def root():
    return {"status": "GitHub Analytics ML Service is running!"}


@app.post("/predict/productivity")
def predict_productivity(data: ProductivityInput):
    features = [
        'commit_frequency', 'active_days_ratio', 'activity_consistency',
        'commit_trend', 'issue_close_ratio', 'total_issues',
        'pr_merge_ratio', 'merged_pr_count', 'repo_age_days'
    ]
    df      = pd.DataFrame([data.model_dump()])[features]
    scaled  = scaler1.transform(df)
    label   = model1.predict(scaled)[0]
    proba   = model1.predict_proba(scaled)[0]
    confidence = round(float(max(proba)) * 100, 2)
    rec     = productivity_recommendation(label, data.model_dump())

    return {
        "label"          : label,
        "confidence"     : confidence,
        "recommendation" : rec,
        "features"       : data.model_dump()
    }


@app.post("/predict/health")
def predict_health(data: HealthInput):
    features = [
        'velocity_stability', 'has_readme', 'has_contributing',
        'has_coc', 'has_license', 'has_description',
        'stars', 'forks_count', 'open_issues_count', 'avg_issue_close_time'
    ]
    d       = data.model_dump()
    df      = pd.DataFrame([d])[features]
    scaled  = scaler2.transform(df)

    # Prediksi health score dari model
    score   = float(model2.predict(scaled)[0])

    # Hitung komponen score untuk breakdown
    scores  = compute_health_score(d)
    scores['health_score'] = round(score, 2)  # pakai prediksi model, bukan formula

    grade, grade_label = get_grade(score)
    recs    = health_recommendations(scores)

    return {
        "healthScore"    : round(score, 2),
        "grade"          : grade,
        "gradeLabel"     : grade_label,
        "breakdown"      : scores,
        "recommendations": recs,
    }


@app.post("/predict/contributor")
def predict_contributor(data: ContributorInput):
    features = ['commit_count', 'contribution_pct', 'active_weeks', 'active_ratio']
    df      = pd.DataFrame([data.model_dump()])[features]
    scaled  = scaler3.transform(df)
    status  = model3.predict(scaled)[0]
    proba   = model3.predict_proba(scaled)[0]
    classes = model3.classes_
    confidence = round(float(max(proba)) * 100, 2)
    rec     = contributor_recommendation(status, data.model_dump())

    return {
        "status"         : status,
        "confidence"     : confidence,
        "recommendation" : rec,
        "probabilities"  : {
            cls: round(float(p) * 100, 2)
            for cls, p in zip(classes, proba)
        },
        "features"       : data.model_dump()
    }


@app.post("/predict/all")
def predict_all(productivity: ProductivityInput, health: HealthInput):
    prod   = predict_productivity(productivity)
    health = predict_health(health)
    return {
        "productivity": prod,
        "health"      : health,
    }