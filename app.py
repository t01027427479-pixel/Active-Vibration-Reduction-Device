import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go

st.set_page_config(
    page_title="능동 진동 저감 장치",
    page_icon="📉",
    layout="wide"
)

st.title("능동 진동 저감 장치 시뮬레이션")
st.write("PID 제어를 이용하여 외부 진동에 대응하고 진동을 줄이는 프로그램입니다.")

st.divider()

# 1. 진동 시스템 설정
st.subheader("1. 진동 시스템 설정")

col1, col2 = st.columns(2)

with col1:
    mass = st.number_input(
        "질량 (kg)",
        min_value=0.1,
        max_value=10.0,
        value=1.0,
        step=0.1
    )

    spring = st.number_input(
        "스프링 상수 (N/m)",
        min_value=10.0,
        max_value=1000.0,
        value=100.0
    )

with col2:
    damping = st.number_input(
        "감쇠 계수 (Ns/m)",
        min_value=0.1,
        max_value=100.0,
        value=2.0
    )

    disturbance = st.slider(
        "외부 진동 크기",
        min_value=0.1,
        max_value=10.0,
        value=3.0
    )

    frequency = st.slider(
        "외부 진동 주파수 (Hz)",
        min_value=0.1,
        max_value=5.0,
        value=1.0
    )

st.divider()

# 2. PID 제어 설정
st.subheader("2. PID 제어 설정")

col1, col2, col3 = st.columns(3)

with col1:
    kp = st.slider("비례 제어 Kp", 0.0, 100.0, 30.0)

with col2:
    ki = st.slider("적분 제어 Ki", 0.0, 100.0, 5.0)

with col3:
    kd = st.slider("미분 제어 Kd", 0.0, 30.0, 8.0)

st.divider()

# 3. 진동 시뮬레이션
st.subheader("3. 진동 제어 결과")

dt = 0.005
duration = 10.0

time = np.arange(0, duration, dt)

# 초기 상태
position_without = 0.0
velocity_without = 0.0

position_with = 0.0
velocity_with = 0.0

integral = 0.0
previous_error = 0.0

position_without_list = []
position_with_list = []
external_force_list = []
control_force_list = []

for t in time:

    # 외부에서 가해지는 진동
    external_force = (
        disturbance * np.sin(2 * np.pi * frequency * t)
    )

    # 제어 장치가 없는 경우
    acceleration_without = (
        external_force
        - damping * velocity_without
        - spring * position_without
    ) / mass

    velocity_without += acceleration_without * dt
    position_without += velocity_without * dt

    # 제어 장치가 있는 경우
    error = -position_with

    integral += error * dt

    derivative = (
        error - previous_error
    ) / dt

    control_force = (
        kp * error
        + ki * integral
        + kd * derivative
    )

    # 제어력 제한
    control_force = np.clip(
        control_force,
        -20,
        20
    )

    acceleration_with = (
        external_force
        + control_force
        - damping * velocity_with
        - spring * position_with
    ) / mass

    velocity_with += acceleration_with * dt
    position_with += velocity_with * dt

    previous_error = error

    position_without_list.append(position_without)
    position_with_list.append(position_with)
    external_force_list.append(external_force)
    control_force_list.append(control_force)

# 4. 그래프 출력
result_df = pd.DataFrame({
    "시간": time,
    "제어 장치 없음": position_without_list,
    "제어 장치 있음": position_with_list,
    "외부 힘": external_force_list,
    "제어 힘": control_force_list
})

fig = go.Figure()

fig.add_trace(go.Scatter(
    x=result_df["시간"],
    y=result_df["제어 장치 없음"],
    mode="lines",
    name="제어 장치 없음"
))

fig.add_trace(go.Scatter(
    x=result_df["시간"],
    y=result_df["제어 장치 있음"],
    mode="lines",
    name="제어 장치 있음"
))

fig.update_layout(
    title="PID 제어 적용 전후 진동 비교",
    xaxis_title="시간 (초)",
    yaxis_title="변위 (m)"
)

st.plotly_chart(fig, use_container_width=True)

# 5. 진동 저감률 계산
st.divider()
st.subheader("4. 진동 저감률 분석")

rms_without = np.sqrt(
    np.mean(np.square(position_without_list))
)

rms_with = np.sqrt(
    np.mean(np.square(position_with_list))
)

if rms_without > 0:
    reduction = (
        (rms_without - rms_with)
        / rms_without
    ) * 100
else:
    reduction = 0

col1, col2, col3 = st.columns(3)

col1.metric(
    "제어 전 RMS 변위",
    f"{rms_without:.5f} m"
)

col2.metric(
    "제어 후 RMS 변위",
    f"{rms_with:.5f} m"
)

col3.metric(
    "진동 저감률",
    f"{reduction:.2f}%"
)

# 6. 수학적 모델
st.divider()
st.subheader("5. 진동 시스템의 수학적 모델")

st.latex(
    r"m\ddot{x}+c\dot{x}+kx=F(t)+u(t)"
)

st.write("""
- m: 질량
- c: 감쇠 계수
- k: 스프링 상수
- x: 변위
- F(t): 외부에서 가해지는 힘
- u(t): PID 제어 장치가 가하는 힘
""")

# 7. 데이터 확인 및 저장
st.divider()
st.subheader("6. 시뮬레이션 데이터")

st.dataframe(
    result_df,
    use_container_width=True
)

st.download_button(
    label="진동 분석 데이터 CSV 다운로드",
    data=result_df.to_csv(index=False).encode("utf-8-sig"),
    file_name="vibration_data.csv",
    mime="text/csv"
)
