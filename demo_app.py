"""
demo_app.py — 중고차 시세 진단 (카카오 T 디자인 컨셉)
실행: streamlit run demo_app.py
"""
import streamlit as st
import joblib
import json
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detector import CarPriceDistortionDetector  # noqa: F401

st.set_page_config(page_title="중고차 시세 진단", layout="centered")

# ===========================================================
# 카카오 T 디자인 토큰 CSS
# ===========================================================
st.markdown("""
<style>
@import url('https://cdn.jsdelivr.net/gh/orioncactus/pretendard@latest/dist/web/static/pretendard.css');

html, body, [class*="css"], .stApp, section[data-testid="stSidebar"] {
    font-family: 'Pretendard', -apple-system, BlinkMacSystemFont, 'Apple SD Gothic Neo', 'Malgun Gothic', 'Noto Sans KR', sans-serif;
}
.stApp { background-color: #F5F6F7; }
.block-container { padding-top: 2.2rem; padding-bottom: 3rem; max-width: 720px; }
section[data-testid="stSidebar"] { background-color: #FFFFFF; border-right: 1px solid #E5E6E8; }
section[data-testid="stSidebar"] .block-container { padding-top: 1.5rem; }

/* 숫자 입력/셀렉트 라운드 */
.stNumberInput input, .stTextInput input { border-radius: 12px !important; }
div[data-baseweb="select"] > div { border-radius: 12px !important; }

/* primary CTA = 카카오 옐로우 */
.stButton > button {
    background-color: #FEE500 !important;
    color: #191919 !important;
    border: none !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    font-size: 16px !important;
    height: 52px !important;
    box-shadow: none !important;
    transition: background-color 0.15s ease;
}
.stButton > button:hover,
.stButton > button:active,
.stButton > button:focus {
    background-color: #F2D900 !important;
    color: #191919 !important;
    border: none !important;
}

/* 카드 */
.kt-card {
    background:#FFFFFF; border-radius:16px; padding:22px;
    margin-bottom:14px; box-shadow:0px 2px 12px rgba(0,0,0,0.08);
}
.kt-car-name { font-size:22px; font-weight:700; color:#191919; line-height:1.35; }
.kt-car-meta { font-size:14px; color:#76787A; margin-top:4px; }

.kt-pill {
    display:inline-block; border-radius:999px; padding:5px 13px;
    font-size:12px; font-weight:700; margin-bottom:12px;
}
.kt-verdict { font-size:22px; font-weight:700; color:#191919; line-height:1.35; margin-bottom:20px; }

.kt-prices { display:flex; gap:10px; margin-bottom:22px; }
.kt-price { flex:1; }
.kt-price-label { font-size:12px; color:#76787A; margin-bottom:5px; }
.kt-price-val {
    font-size:19px; font-weight:700; color:#191919;
    font-feature-settings:'tnum'; font-variant-numeric:tabular-nums;
}
.kt-price-val span { font-size:13px; font-weight:600; color:#76787A; margin-left:2px; }

.kt-section-label { font-size:13px; font-weight:700; color:#A2A4A6; margin-bottom:12px; letter-spacing:0.02em; }
.kt-interp { font-size:15px; color:#4B4F54; line-height:1.65; }

.kt-check { font-size:14px; color:#4B4F54; line-height:1.5; padding:9px 0; border-bottom:1px solid #F5F6F7; }
.kt-check:last-child { border-bottom:none; }
.kt-check-warn { color:#F5444C; font-weight:600; }

.kt-factor { display:flex; justify-content:space-between; align-items:center; padding:10px 0; border-bottom:1px solid #F5F6F7; }
.kt-factor:last-child { border-bottom:none; }
.kt-factor-name { font-size:14px; color:#4B4F54; }
.kt-factor-val { font-size:14px; font-weight:700; font-feature-settings:'tnum'; font-variant-numeric:tabular-nums; }

.kt-hero-title { font-size:24px; font-weight:700; color:#191919; }
.kt-hero-sub { font-size:14px; color:#76787A; margin-top:6px; line-height:1.55; }
.kt-empty { background:#FFFFFF; border-radius:16px; padding:24px; box-shadow:0px 2px 12px rgba(0,0,0,0.08); }
.kt-empty-line { font-size:15px; color:#4B4F54; line-height:1.7; }
.kt-empty-eg { font-size:13px; color:#76787A; line-height:1.8; }
</style>
""", unsafe_allow_html=True)

# ===========================================================
# 모델 로드
# ===========================================================
@st.cache_resource
def load_model():
    here = os.path.dirname(os.path.abspath(__file__))
    required = ['detector.joblib', 'quantile_models.joblib', 'categories.json']
    missing = [f for f in required if not os.path.exists(os.path.join(here, f))]
    if missing:
        st.error(
            "필요한 모델 파일이 없어요: **" + ", ".join(missing) + "**\n\n"
            "GitHub 레포의 `demo_app.py`와 같은 폴더에 위 파일을 모두 올려주세요. "
            "(특히 `quantile_models.joblib`은 용량이 커서 누락되기 쉬워요.)"
        )
        st.stop()
    det = joblib.load(os.path.join(here, 'detector.joblib'))
    qm = joblib.load(os.path.join(here, 'quantile_models.joblib'))
    with open(os.path.join(here, 'categories.json'), 'r', encoding='utf-8') as f:
        cats = json.load(f)
    return det, qm['models'], qm['correction'], cats

det, QM, CORR, cats = load_model()

# ===========================================================
# 분석 로직
# ===========================================================
def predict_interval(car_info):
    X, _ = det._prepare_input(car_info)
    Xt = det.pipeline.named_steps['prep'].transform(X)
    lo = float(np.expm1(QM[0.1].predict(Xt)[0] - CORR))
    mid = float(np.expm1(QM[0.5].predict(Xt)[0]))
    hi = float(np.expm1(QM[0.9].predict(Xt)[0] + CORR))
    return min(lo, hi), mid, max(lo, hi)

def car_factors(car_info):
    down = []
    acc = car_info.get('accident_cnt') or 0
    cost = car_info.get('total_accident_cost') or 0
    mil = car_info.get('mileage') or 0
    own = car_info.get('owner_change_cnt') or 0
    if acc >= 1: down.append(f"사고 {int(acc)}회 이력")
    if cost > 0: down.append(f"수리비 {int(cost):,}만원")
    if mil >= 100000: down.append(f"많은 주행거리({mil/10000:.0f}만km)")
    if own >= 3: down.append("잦은 소유자 변경")
    if car_info.get('loan'): down.append("저당·압류 이력")
    return down

def analyze(car_info, listed):
    lo, mid, hi = predict_interval(car_info)
    down = car_factors(car_info)
    acc = car_info.get('accident_cnt') or 0

    if listed < lo:
        gap = (lo - listed) / lo * 100
        pos = f"정상 시세 하한보다 {gap:.0f}% 낮아요"
        verdict, flag = "시세보다 많이 저렴해요", 'LOW'
    elif listed > hi:
        gap = (listed - hi) / hi * 100
        pos = f"정상 시세 상한보다 {gap:.0f}% 높아요"
        verdict, flag = "시세보다 비싼 편이에요", 'HIGH'
    else:
        pos = "정상 시세 범위 안이에요"
        verdict, flag = "정상 시세 범위예요", 'NORMAL'

    s = []
    if down:
        s.append(f"{' · '.join(down)} 때문에 예측 적정가가 동급 평균보다 낮게 잡혔어요.")
    else:
        s.append("무사고에 상태도 양호해서 가격을 낮출 만한 요인이 거의 없어요.")
    s.append(f"이 사양의 정상 시세는 {lo:,.0f}~{hi:,.0f}만원인데, 매물가 {listed:,.0f}만원은 {pos}.")
    if flag == 'LOW':
        if down:
            s.append(f"{down[0]}을(를) 감안해도 더 저렴한 편이라, 미끼매물이나 숨은 하자가 없는지 직접 확인해 보세요.")
        else:
            s.append("가격을 낮출 사유가 뚜렷하지 않은데도 시세보다 많이 저렴해요. 미끼매물일 수 있으니 특히 조심하세요.")
    elif flag == 'NORMAL':
        if down:
            s.append("차량 상태를 감안하면 납득되는 가격이라, 지금 데이터로는 이상 신호가 없어요.")
        else:
            s.append("정상 시세 범위 안에 있는 합리적인 가격이에요.")
    else:
        s.append("같은 사양 대비 비싼 편이에요. 옵션 구성을 확인하거나 가격을 협상해 보세요.")

    return dict(lo=lo, mid=mid, hi=hi, flag=flag, verdict=verdict, interp=' '.join(s))


def range_bar(lo, mid, hi, listed, color):
    axis_min = min(lo, listed) * 0.90
    axis_max = max(hi, listed) * 1.10
    span = axis_max - axis_min if axis_max > axis_min else 1
    def pct(v): return max(0, min(100, (v - axis_min) / span * 100))
    lo_p, hi_p, mid_p, lst_p = pct(lo), pct(hi), pct(mid), pct(listed)
    width_p = max(hi_p - lo_p, 1)
    return f"""
<div style="position:relative; height:88px; margin-top:6px;">
  <div style="position:absolute; top:42px; left:0; right:0; height:10px; background:#EBECED; border-radius:5px;"></div>
  <div style="position:absolute; top:42px; left:{lo_p:.1f}%; width:{width_p:.1f}%; height:10px; background:{color}; opacity:0.22; border-radius:5px;"></div>
  <div style="position:absolute; top:36px; left:calc({mid_p:.1f}% - 1px); width:2px; height:22px; background:#A2A4A6;"></div>
  <div style="position:absolute; top:60px; left:{mid_p:.1f}%; transform:translateX(-50%); font-size:11px; color:#A2A4A6; white-space:nowrap; font-variant-numeric:tabular-nums;">적정 {mid:,.0f}</div>
  <div style="position:absolute; top:34px; left:calc({lst_p:.1f}% - 9px); width:18px; height:18px; background:{color}; border:3px solid #FFFFFF; border-radius:50%; box-shadow:0 1px 5px rgba(0,0,0,0.22);"></div>
  <div style="position:absolute; top:8px; left:{lst_p:.1f}%; transform:translateX(-50%); font-size:13px; font-weight:700; color:{color}; white-space:nowrap; font-variant-numeric:tabular-nums;">매물 {listed:,.0f}</div>
  <div style="position:absolute; top:72px; left:{lo_p:.1f}%; transform:translateX(-50%); font-size:11px; color:#A2A4A6; font-variant-numeric:tabular-nums;">{lo:,.0f}</div>
  <div style="position:absolute; top:72px; left:{hi_p:.1f}%; transform:translateX(-50%); font-size:11px; color:#A2A4A6; font-variant-numeric:tabular-nums;">{hi:,.0f}</div>
</div>
"""

FEAT_KR = {'car_age_months':'차령','mileage':'주행거리','accident_cnt':'사고 횟수',
           'owner_change_cnt':'소유자 변경','total_accident_cost_log':'총 수리비','loan':'저당·압류'}
def feat_kr(fn):
    if fn in FEAT_KR: return FEAT_KR[fn]
    if fn.startswith('brand_'): return f"브랜드: {fn[6:]}"
    if fn.startswith('model_'): return f"모델: {fn[6:]}"
    if fn.startswith('fuel_'): return f"연료: {fn[5:]}"
    return fn

# ===========================================================
# 헤더
# ===========================================================
st.markdown("""
<div style="margin-bottom:18px;">
  <div class="kt-hero-title">중고차 시세 진단</div>
  <div class="kt-hero-sub">매물 정보를 입력하면 정상 시세 범위를 알려드리고,<br>매물가가 그 범위에서 얼마나·왜 벗어났는지 진단해 드려요.</div>
</div>
""", unsafe_allow_html=True)

# ===========================================================
# 사이드바 입력
# ===========================================================
with st.sidebar:
    st.markdown("**차량 정보**")
    brand_options = cats['brands']
    default_idx = brand_options.index('현대') if '현대' in brand_options else 0
    brand = st.selectbox("브랜드", brand_options, index=default_idx)
    model_options = cats['brand_models'].get(brand, [])
    model = st.selectbox("모델명", model_options)
    year = st.number_input("연식", min_value=1990, max_value=2026, value=2020, step=1)
    listed_price = st.number_input("매물 가격 (만원)", min_value=1, value=2000, step=10)

    st.markdown("---")
    st.markdown("**선택 입력**")
    st.caption("입력하면 진단이 더 정확해져요")
    mileage = st.number_input("주행거리 (km)", min_value=0, value=0, step=1000,
                              help="0이면 평균값으로 처리해요")
    fuel = st.selectbox("연료", ["(선택안함)"] + cats['fuels'])
    accident_cnt = st.number_input("사고 횟수", min_value=0, value=0, step=1)
    total_cost = st.number_input("총 사고수리비 (만원)", min_value=0, value=0, step=10)
    owner_cnt = st.number_input("소유자 변경 횟수", min_value=0, value=0, step=1)
    loan = st.checkbox("저당·압류 이력 있음")

    st.markdown("")
    analyze_btn = st.button("진단하기", type="primary", use_container_width=True)

    st.markdown("---")
    st.caption(f"학습 {det.train_rows:,}대 · R²(log) {det.metrics['r2_log']:.2f} · MAPE {det.metrics['mape_pct']:.0f}%")
    st.caption("예측 구간: Quantile XGBoost + CQR (80%)")

# ===========================================================
# 분석 전 안내
# ===========================================================
if not analyze_btn:
    st.markdown("""
<div class="kt-empty">
  <div class="kt-empty-line"><b>왼쪽에서 차량 정보를 입력하고 진단하기를 눌러주세요.</b></div>
  <div style="height:14px;"></div>
  <div class="kt-empty-line" style="font-size:14px; color:#76787A;">
    같은 사양 차량들이 실제 거래되는 <b>정상 시세 범위</b>를 예측하고,
    매물가가 그 범위 안인지 / 설명되지 않는 저가인지 진단해 드려요.
    사고·주행거리로 설명되는 저가는 정상으로, 사유 없이 너무 싼 매물만 의심으로 표시해요.
  </div>
  <div style="height:18px;"></div>
  <div class="kt-section-label">예시로 비교해 보세요</div>
  <div class="kt-empty-eg">
    · 그랜저 IG / 2021 / 매물가 2,400만원 → 정상<br>
    · 팰리세이드 / 2020 / 무사고 / 1,700만원 → 의심 (사유 없는 저가)<br>
    · K5 3세대 / 2020 / 사고 8회·수리비 1,200 / 950만원 → 의심<br>
    · K5 3세대 / 2020 / 사고 5회·수리비 600 / 1,450만원 → 정상 (사고 감안)
  </div>
</div>
""", unsafe_allow_html=True)
    st.stop()

# ===========================================================
# 분석 실행
# ===========================================================
car_info = {
    'brand': brand, 'model': model, 'year': int(year),
    'mileage': float(mileage) if mileage > 0 else None,
    'fuel': fuel if fuel != "(선택안함)" else None,
    'accident_cnt': float(accident_cnt),
    'total_accident_cost': float(total_cost),
    'owner_change_cnt': float(owner_cnt),
    'loan': 1 if loan else 0,
}

with st.spinner("진단하고 있어요"):
    result = det.assess_listing(car_info, float(listed_price), explain=True)
    a = analyze(car_info, float(listed_price))

STATUS = {
    'NORMAL': ('정상', '#0FB882', 'rgba(15,184,130,0.12)'),
    'LOW':    ('의심', '#F5444C', 'rgba(245,68,76,0.12)'),
    'HIGH':   ('주의', '#FF8A00', 'rgba(255,138,0,0.12)'),
}
label, color, pill_bg = STATUS[a['flag']]

# 차량 메타
meta = [f"{int(year)}년식"]
if mileage > 0: meta.append(f"{mileage/10000:.0f}만km")
meta.append("무사고" if accident_cnt == 0 else f"사고 {int(accident_cnt)}회")
if fuel != "(선택안함)": meta.append(fuel)
meta_str = " · ".join(meta)

# 메인 판정 카드
main_card = f"""
<div class="kt-card">
  <div class="kt-car-name">{brand} {model}</div>
  <div class="kt-car-meta">{meta_str}</div>
  <div style="height:18px;"></div>
  <span class="kt-pill" style="background:{pill_bg}; color:{color};">{label}</span>
  <div class="kt-verdict">{a['verdict']}</div>
  <div class="kt-prices">
    <div class="kt-price">
      <div class="kt-price-label">매물가</div>
      <div class="kt-price-val" style="color:{color};">{listed_price:,.0f}<span>만원</span></div>
    </div>
    <div class="kt-price">
      <div class="kt-price-label">예측 적정가</div>
      <div class="kt-price-val">{a['mid']:,.0f}<span>만원</span></div>
    </div>
    <div class="kt-price">
      <div class="kt-price-label">정상 시세 범위</div>
      <div class="kt-price-val">{a['lo']:,.0f}~{a['hi']:,.0f}</div>
    </div>
  </div>
  {range_bar(a['lo'], a['mid'], a['hi'], float(listed_price), color)}
</div>
"""

# 해석 카드
interp_card = f"""
<div class="kt-card">
  <div class="kt-section-label">진단 해석</div>
  <div class="kt-interp">{a['interp']}</div>
</div>
"""

# 검토사항 카드
checks = ""
for item in result['추가검토사항']:
    if '[경고]' in item:
        checks += f'<div class="kt-check kt-check-warn">{item.replace("[경고] ", "")}</div>'
    else:
        checks += f'<div class="kt-check">{item}</div>'
check_card = f"""
<div class="kt-card">
  <div class="kt-section-label">확인하면 좋아요</div>
  {checks}
</div>
"""

# SHAP 카드
factors = ""
for f in result['주요_영향요인']:
    fn = feat_kr(f['feature'])
    val = f['price_effect_pct']
    fcolor = '#3478F6' if f['direction'] == '↑' else '#76787A'
    sign = '+' if val >= 0 else ''
    factors += f'<div class="kt-factor"><span class="kt-factor-name">{fn}</span><span class="kt-factor-val" style="color:{fcolor};">{sign}{val:.1f}%</span></div>'
shap_card = f"""
<div class="kt-card">
  <div class="kt-section-label">가격 결정 요인 (SHAP)</div>
  {factors}
</div>
"""

st.markdown(main_card + interp_card + check_card + shap_card, unsafe_allow_html=True)

st.markdown("""
<div style="text-align:center; color:#A2A4A6; font-size:12px; margin-top:8px; line-height:1.6;">
  한동대학교 ML 팀프로젝트 · 러닝(Running) 머신팀 · 2026<br>
  본 결과는 통계적 추정이에요. 실제 매물은 직접 점검을 권장해요.
</div>
""", unsafe_allow_html=True)
