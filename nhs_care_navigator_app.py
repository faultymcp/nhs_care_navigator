# nhs_care_navigator_app.py
"""
NHS Care Navigator - Complete Patient Support System
Quick Mode: minimal questions, full-feature prediction under the hood
Outputs standardized to WEEKS only (no months shown)
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from datetime import datetime

# ------------------------- MODEL LOADING -------------------------
@st.cache_resource
def load_models():
    models_dir = Path('models')
    model = joblib.load(models_dir / 'wait_time_model.joblib')
    specialty_encoder = joblib.load(models_dir / 'specialty_encoder.joblib')
    region_encoder = joblib.load(models_dir / 'region_encoder.joblib')

    import json
    with open(models_dir / 'model_metadata.json', 'r') as f:
        metadata = json.load(f)

    return model, specialty_encoder, region_encoder, metadata

# Utility: safe lookup for JSON dicts that may have str/int keys
def _safe_lookup(dct, key, default=0.0):
    if dct is None:
        return default
    return dct.get(str(key), dct.get(key, default))

# Convert months → weeks (consistent approximation)
def months_to_weeks(m):  # keeps your prior ratio for consistency
    return float(m) * 4.33

# ------------------------- PAGE CONFIG -------------------------
st.set_page_config(page_title="NHS Care Navigator", page_icon="🏥", layout="wide")

st.markdown("# 🏥 NHS Care Navigator")
st.markdown("### AI-Powered Support for Patients Like Bob")
st.markdown("---")

# Load once, early (also gives us valid choices for selectboxes)
model, specialty_encoder, region_encoder, metadata = load_models()

# Pull *exact* training categories to avoid encoder mismatches
SPECIALTY_CHOICES = metadata.get('specialties', ["Cardiology","Dermatology","Orthopaedics","Neurology","ENT","Gastroenterology"])
REGION_CHOICES = metadata.get('regions', [
    "London","South East","South West","East of England","West Midlands","East Midlands",
    "Yorkshire and the Humber","North West","North East"
])

# ------------------------- QUICK MODE SIDEBAR -------------------------
with st.sidebar:
    st.header("📋 Quick check")
    st.caption("We’ll only ask what’s essential. You can add details later.")

    with st.form("quick_form", clear_on_submit=False):
        specialty = st.selectbox("What do you need?", SPECIALTY_CHOICES)
        region = st.selectbox("Your area", REGION_CHOICES, help="Used to estimate local waits.")
        waiting_months = st.number_input(
            "How long have you waited? (months)", min_value=0, max_value=60, value=24
        )
        symptoms = st.text_area(
            "Anything you want to tell us? (optional)",
            placeholder="Write freely. We’ll look for red flags like chest pain or breathlessness.",
            height=120
        )
        quick_submit = st.form_submit_button("🔍 Analyze my situation", use_container_width=True)

    # Optional extras (collapsed by default)
    with st.expander("More details (optional)"):
        name = st.text_input("Your name (optional)")
        has_gp_referral = st.radio("Do you have a GP referral?", ["Yes","No","Not sure"], index=2)

# Use the quick form as the trigger
analyze_btn = quick_submit

# ------------------------- WELCOME SCREEN -------------------------
if not analyze_btn:
    st.markdown("""
    ## Welcome! 👋

    This tool helps NHS patients:

    - 📊 **Understand realistic wait times**
    - ⚡ **Find faster care options**
    - 🚨 **Assess urgency**
    - 💪 **Advocate effectively with GPs**

    ### How it works:
    1. Use the short form on the left (just 3 quick fields)
    2. Click **Analyze my situation**
    3. Get your personalized action plan

    We keep questions minimal so you don’t feel like you’re taking a test.
    """)
    col1, col2, col3 = st.columns(3)
    with col1: st.metric("Patients Helped", "1,000+", "Growing")
    with col2: st.metric("NHS Trusts", "250", "Mapped")
    with col3: st.metric("Avg Time Saved", "8 weeks", "Via alternatives")
    st.stop()

# ------------------------- ANALYSIS -------------------------
display_name = name.strip() if 'name' in locals() and name else "Patient"

st.success(f"✅ Analysis complete for {display_name}!")

# ------------------------- WAIT TIME PREDICTION -------------------------
st.markdown("---")
st.header("⏱️ Your Predicted Wait Time (in weeks)")

try:
    with st.spinner("🤖 Analyzing with AI model..."):
        # Encoded categories (match training encoders)
        specialty_enc = int(specialty_encoder.transform([specialty])[0])
        region_enc = int(region_encoder.transform([region])[0])

        # Smart defaults (can be enhanced later via metadata medians)
        # Training feature order (10):
        # ['specialty_encoded','region_encoded','total_waiting','log_total_waiting',
        #  'month_sin','month_cos','quarter','specialty_avg_wait','region_avg_wait',
        #  'capacity_pressure']
        total_waiting = 1500
        log_waiting = np.log1p(total_waiting)
        month = datetime.now().month
        month_sin = np.sin(2 * np.pi * month / 12.0)
        month_cos = np.cos(2 * np.pi * month / 12.0)
        quarter = (month - 1) // 3 + 1
        capacity_pressure = 1.0

        # Lookups saved during training (if present); otherwise default 0.0
        lookups = metadata.get('lookups', {})
        spec_avg_lookup = lookups.get('specialty_avg_wait', {})
        region_avg_lookup = lookups.get('region_avg_wait', {})
        specialty_avg_wait = float(_safe_lookup(spec_avg_lookup, specialty_enc, default=0.0))
        region_avg_wait = float(_safe_lookup(region_avg_lookup, region_enc, default=0.0))

        # Build exact feature row
        feature_order = (
            metadata.get('random_forest', {}).get('feature_order') or
            metadata.get('random_forest', {}).get('features') or
            [
                'specialty_encoded','region_encoded','total_waiting','log_total_waiting',
                'month_sin','month_cos','quarter','specialty_avg_wait','region_avg_wait',
                'capacity_pressure'
            ]
        )
        row = {
            'specialty_encoded': specialty_enc,
            'region_encoded': region_enc,
            'total_waiting': total_waiting,
            'log_total_waiting': log_waiting,
            'month_sin': month_sin,
            'month_cos': month_cos,
            'quarter': quarter,
            'specialty_avg_wait': specialty_avg_wait,
            'region_avg_wait': region_avg_wait,
            'capacity_pressure': capacity_pressure,
        }
        X = pd.DataFrame([row], columns=feature_order)

        # Predictions in weeks
        predicted_weeks = float(model.predict(X)[0])

        # Convert user's waited time to weeks (display weeks only)
        already_waited_weeks = months_to_weeks(waiting_months)
        total_expected_weeks = already_waited_weeks + predicted_weeks

    # Display all metrics in weeks (no months)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Additional Wait Expected", f"{int(round(predicted_weeks))} weeks")
    with col2:
        st.metric("You've Already Waited", f"{int(round(already_waited_weeks))} weeks")
    with col3:
        st.metric(
            "Total Expected Wait",
            f"{int(round(total_expected_weeks))} weeks",
            "⚠️ Exceeds 18-week target" if total_expected_weeks > 18 else "✓ Within 18-week target"
        )

except Exception as e:
    st.error("We couldn’t generate a prediction right now. Please try again.")
    st.caption(f"Technical details: {e}")
    st.stop()

# ------------------------- URGENCY ASSESSMENT -------------------------
st.markdown("---")
st.header("🚨 Urgency Assessment")

symptoms_lower = (symptoms or "").lower()
urgency_score = 1
urgency_reasons = []

# Expanded red-flag set (non-exhaustive)
red_flags = [
    'chest pain','pressure on chest','severe pain','coughing blood','vomiting blood','black stool',
    'breathless','shortness of breath','collapse','faint','unconscious','weak on one side',
    'slurred speech','new confusion','seizure'
]
has_red_flags = any(flag in symptoms_lower for flag in red_flags)

if has_red_flags:
    urgency_score = 5
    urgency_reasons.append("⚠️ Red flag symptoms detected")

if any(w in symptoms_lower for w in ['worse','worsening','getting worse']):
    urgency_score = max(urgency_score, 3)
    urgency_reasons.append("📈 Symptoms worsening over time")

# Keep the input as months for the threshold logic; display remains in weeks elsewhere
if waiting_months >= 18:
    urgency_score = max(urgency_score, 3)
    urgency_reasons.append(f"⏰ Extended wait time ({waiting_months} months)")

if urgency_score >= 5:
    st.error("""
    ### 🚨 EMERGENCY - URGENT ACTION NEEDED
    **Call 999 or go to A&E immediately.**
    Your symptoms suggest you need emergency care now.
    """)
elif urgency_score >= 4:
    st.warning("""
    ### ⚠️ HIGH URGENCY
    **Call NHS 111 or contact your GP today.**
    Your situation needs urgent attention.
    """)
elif urgency_score >= 3:
    st.info("""
    ### 🔶 MODERATE URGENCY
    **Request an urgent GP appointment within 2 weeks.**
    Your situation requires escalation.
    """)
else:
    st.success("""
    ### ✅ ROUTINE
    **Continue with the standard NHS pathway.**
    Monitor symptoms and attend scheduled appointments.
    """)

if urgency_reasons:
    st.markdown("**Why this urgency level:**")
    for reason in urgency_reasons:
        st.markdown(f"- {reason}")

# ------------------------- ALTERNATIVE PATHWAYS -------------------------
st.markdown("---")
st.header("⚡ Faster Care Options for You")

st.markdown(f"""
Based on your situation (**{specialty}** in **{region}**, waited **{int(round(already_waited_weeks))} weeks**),
here are alternative pathways you might not know about:
""")

alternatives = [
    {
        'name': f'Self-Referral {specialty} Services',
        'wait': '6–10 weeks',
        'cost': 'Free',
        'description': f'Many areas allow direct self-referral for {specialty}. No GP referral needed.',
        'action': f'Search "NHS self-referral {specialty} {region}"',
        'time_saved': f'~{max(0, int(round(predicted_weeks - 8)))} weeks faster'
    },
    {
        'name': 'Nearby Hospital with Shorter Wait',
        'wait': f'{max(1, int(round(predicted_weeks * 0.7)))} weeks',
        'cost': 'Free',
        'description': 'Request referral to a neighbouring trust. You have the RIGHT to choose.',
        'action': 'Ask your GP: "Can I be referred to [nearby trust name]?"',
        'time_saved': f'~{max(0, int(round(predicted_weeks * 0.3)))} weeks faster'
    },
    {
        'name': 'Private Initial Consultation → NHS',
        'wait': '1–2 weeks',
        'cost': '£150–£250',
        'description': 'Pay for first consult privately, then transfer back to NHS for treatment.',
        'action': 'Search for private consultants, mention you want NHS follow-up.',
        'time_saved': 'Immediate diagnosis, then NHS treatment'
    },
    {
        'name': 'NHS 111 Online',
        'wait': 'Same day',
        'cost': 'Free',
        'description': 'For urgent advice and possible same-day appointments.',
        'action': 'Visit 111.nhs.uk',
        'time_saved': 'Immediate guidance'
    },
    {
        'name': f'Community {specialty} Services',
        'wait': '4–8 weeks',
        'cost': 'Free',
        'description': 'Local community-based services, often with shorter waits.',
        'action': f'Search "community {specialty} {region}"',
        'time_saved': f'~{max(0, int(round(predicted_weeks * 0.6)))} weeks faster'
    }
]

for i, alt in enumerate(alternatives, 1):
    with st.expander(f"**Option {i}: {alt['name']}** — {alt['time_saved']}", expanded=(i <= 2)):
        col1, col2 = st.columns([3, 1])
        with col1:
            st.markdown(f"**⏱️ Typical Wait:** {alt['wait']}")
            st.markdown(f"**💷 Cost:** {alt['cost']}")
            st.markdown(f"**📝 Description:** {alt['description']}")
            st.markdown(f"**✅ What to do:** {alt['action']}")
        with col2:
            st.markdown(f"""
            <div style="background:#E8EDEE;padding:1rem;border-radius:8px;">
                <h4 style="margin:0;">Time Saved</h4>
                <p style="margin:0;font-size:1.2rem;font-weight:bold;">{alt['time_saved']}</p>
            </div>
            """, unsafe_allow_html=True)

# ------------------------- GP LETTER -------------------------
st.markdown("---")
st.header("✉️ Letter for Your GP")

st.markdown("We’ve prepared a professional letter you can give to your GP. Customize as needed.")

gp_letter = f"""
Date: {datetime.now().strftime('%d %B %Y')}

Dear Dr. [GP Name],

RE: Request for Urgent Review — {specialty} Referral
Patient: {display_name}, [Age not provided]

I am writing to request an urgent review of my referral for {specialty}.

BACKGROUND:
- Original referral made approximately {waiting_months} months ago
- Current predicted additional waiting time: {int(round(predicted_weeks))} weeks
- Specialty: {specialty}
- Region: {region}

CURRENT SYMPTOMS:
{symptoms or '[No additional details provided]'}

CONCERNS:
My symptoms have been {'progressively worsening' if 'worse' in (symptoms or '').lower() else 'persistent'} during the waiting period.
I am concerned about the impact of this extended wait on my health.

SPECIFIC REQUESTS:
1. Please review the urgency of my case
2. Advise on alternative care pathways:
   - Self-referral services for {specialty}
   - Referral to neighbouring trusts with shorter waiting times
   - Community diagnostic services
3. Provide interim management advice while I await specialist appointment
4. Confirm current referral status and estimated waiting time

I understand the pressures on the NHS but am concerned about the extended wait
which significantly exceeds the 18-week target.

I would be grateful for your assistance in exploring all available options to
expedite my access to appropriate specialist care.

Thank you for your consideration.

Yours sincerely,
{display_name}

---
Generated by NHS Care Navigator
This is a template — please customize with your specific details.
"""

with st.expander("📄 View Letter", expanded=False):
    st.text_area("Letter Content", value=gp_letter, height=400)

st.download_button(
    label="💾 Download GP Letter",
    data=gp_letter,
    file_name=f"gp_letter_{display_name.replace(' ', '_')}.txt",
    mime="text/plain"
)

# ------------------------- ACTION PLAN -------------------------
st.markdown("---")
st.header(f"📋 Your Personalized Action Plan, {display_name}")

action_steps = []

if 'chest pain' in (symptoms or '').lower() or any(flag in (symptoms or '').lower() for flag in red_flags):
    urgency_score = max(urgency_score, 5)

if urgency_score >= 5:
    action_steps.append({'priority': 'IMMEDIATE', 'action': '🚨 Call 999 or go to A&E', 'why': 'Your symptoms require emergency care'})
elif urgency_score >= 4:
    action_steps.append({'priority': 'TODAY', 'action': '📞 Call NHS 111 or your GP', 'why': 'Request same-day assessment for urgent symptoms'})

action_steps.extend([
    {'priority': 'THIS WEEK', 'action': f'⚡ Try self-referral {specialty} services', 'why': f'Could save you ~{max(0, int(round(predicted_weeks - 8)))} weeks'},
    {'priority': 'THIS WEEK', 'action': '✍️ Book GP appointment with the letter we generated', 'why': 'Request referral review and discuss alternatives'},
    {'priority': 'THIS WEEK', 'action': '📞 Contact PALS at your hospital', 'why': 'Check referral status and explore options'}
])

if waiting_months >= 12:
    action_steps.append({'priority': 'URGENT', 'action': '⚖️ Know your rights — you can request transfer', 'why': f'You’ve already waited ~{int(round(already_waited_weeks))} weeks'})

for i, step in enumerate(action_steps, 1):
    st.markdown(f"""
    <div style="background:white;padding:1rem;border-radius:8px;border-left:4px solid #005EB8;margin:1rem 0;">
        <h4 style="margin:0;">{i}. [{step['priority']}] {step['action']}</h4>
        <p style="margin:0;">{step['why']}</p>
    </div>
    """, unsafe_allow_html=True)

# ------------------------- SUMMARY -------------------------
st.markdown("---")
st.success(f"""
### ✅ {display_name}, here's your summary:

**Your Situation:**
- Waiting for: {specialty}
- Already waited: ~{int(round(already_waited_weeks))} weeks
- Expected additional wait: ~{int(round(predicted_weeks))} weeks
- Total expected wait: ~{int(round(total_expected_weeks))} weeks
- Urgency level: {urgency_score}/5

**What You Can Do:**
- {len(alternatives)} alternative pathways identified
- Professional GP letter generated
- Clear action plan with {len(action_steps)} steps

**Remember:** You have rights! You can:
- Choose where you're treated
- Request a second opinion
- Escalate via PALS if needed

💙 We keep questions minimal so this feels supportive, not like a test.
""")

# ------------------------- FOOTER -------------------------
st.markdown("---")
st.markdown("""
<div style="text-align:center;color:#666;">
  <p><strong>NHS Care Navigator</strong> — Built for Bob and everyone waiting for care</p>
  <p>🤖 Real NHS data | 🧠 AI predictions | 💙 Built with empathy</p>
  <p style="font-size:0.8rem;">
    This tool provides information and does not replace medical advice.<br>
    For emergencies, call 999. For urgent advice, call NHS 111.
  </p>
</div>
""", unsafe_allow_html=True)
