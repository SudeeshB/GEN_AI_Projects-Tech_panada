"""Streamlit review dashboard for AI-assisted disaster report triage.

Run from this folder with: streamlit run disaster.py
Train the model in train_model.ipynb first. Reports and predictions are unverified.
"""
from __future__ import annotations

import difflib
import math
import os
from pathlib import Path
from urllib.parse import quote

import joblib
import pandas as pd
import requests
import streamlit as st
try:
    from streamlit_geolocation import streamlit_geolocation
except ImportError:
    streamlit_geolocation = None


st.set_page_config(page_title="Disaster Response Triage", page_icon="🆘", layout="wide")
st.title("🆘 Disaster Response Triage")
st.caption("Prototype for organizing sample reports. All reports and AI suggestions are UNVERIFIED.")

HERE = Path(__file__).resolve().parent
DEFAULT_MESSAGES = Path(r"C:\Users\acer\Downloads\disaster\disaster_messages.csv")
DEFAULT_CATEGORIES = Path(r"C:\Users\acer\Downloads\disaster\disaster_categories.csv")
MODEL_PATH = HERE / "disaster_model.joblib"
OVERPASS_URL = os.environ.get("DISASTER_OVERPASS_URL", "https://overpass.private.coffee/api/interpreter")
OVERPASS_FALLBACKS = [
    "https://overpass-api.de/api/interpreter",
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
]

URGENT_TERMS = {
    "medical_help": ("injured", "medical", "ambulance", "bleeding", "hospital", "medicine"),
    "search_and_rescue": ("trapped", "rescue", "missing", "stranded", "buried"),
    "water": ("no water", "drinking water", "thirsty"),
    "shelter": ("homeless", "shelter", "roof", "displaced"),
    "food": ("no food", "hungry", "food needed"),
}


@st.cache_resource
def load_model(path: str, modified: float):
    del modified
    return joblib.load(path)


def uploaded_or_default(upload, default_path: Path):
    if upload is not None:
        return pd.read_csv(upload)
    if default_path.exists():
        return pd.read_csv(default_path)
    return None


def get_data():
    with st.sidebar:
        st.header("Sample data")
        msg_upload = st.file_uploader("Upload disaster_messages.csv", type="csv", key="messages")
        cat_upload = st.file_uploader("Upload disaster_categories.csv", type="csv", key="categories")
    try:
        messages = uploaded_or_default(msg_upload, DEFAULT_MESSAGES)
        categories = uploaded_or_default(cat_upload, DEFAULT_CATEGORIES)
        if messages is None or categories is None:
            return None
        if not {"id", "message"}.issubset(messages.columns):
            st.error("Messages CSV must contain id and message columns.")
            return None
        if not {"id", "categories"}.issubset(categories.columns):
            st.error("Categories CSV must contain id and categories columns.")
            return None
        return messages.merge(categories[["id", "categories"]], on="id", how="left").drop_duplicates("id")
    except Exception as exc:
        st.error(f"Could not read the CSV files: {exc}")
        return None


def suggest_categories(text: str, artifact) -> list[tuple[str, float]]:
    vector = artifact["vectorizer"].transform([text])
    scores = {}
    for label in artifact["labels"]:
        if label in artifact["constants"]:
            score = float(artifact["constants"][label])
        else:
            model = artifact["models"].get(label)
            if model is None:
                continue
            score = float(model.predict_proba(vector)[0][list(model.classes_).index(1)])
        scores[label] = score
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)[:6]


def assess_urgency(text: str, categories: list[str]) -> tuple[str, list[str]]:
    lower = text.lower()
    reasons = []
    if any(term in lower for term in ("life threatening", "critical", "trapped", "severe bleeding", "people are dying")):
        reasons.append("Text contains explicit immediate-danger wording")
    for category, terms in URGENT_TERMS.items():
        if category in categories or any(term in lower for term in terms):
            reasons.append(f"Possible {category.replace('_', ' ')} need")
    if not reasons:
        return "Review", ["No configured urgency signal found; this does not mean the report is safe to ignore"]
    if any("immediate-danger" in reason for reason in reasons):
        return "High (provisional)", reasons
    return "Needs review (provisional)", reasons


def possible_duplicate(text: str, messages: pd.Series) -> tuple[str, float]:
    query = " ".join(text.lower().split())
    best_id, best_score = "None found", 0.0
    for idx, candidate in messages.items():
        score = difflib.SequenceMatcher(None, query, " ".join(str(candidate).lower().split())).ratio()
        if score > best_score:
            best_id, best_score = str(idx), score
    return best_id, best_score


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance between two latitude/longitude coordinates."""
    radius = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    d_phi = math.radians(lat2 - lat1)
    d_lambda = math.radians(lon2 - lon1)
    a = math.sin(d_phi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(d_lambda / 2) ** 2
    return 2 * radius * math.asin(min(1.0, math.sqrt(a)))


@st.cache_data(ttl=600, show_spinner=False)
def get_nearby_osm_services(latitude: float, longitude: float, radius_m: int, endpoint: str) -> pd.DataFrame:
    """Fetch nearby mapped hospitals, police, fire, and ambulance services from OSM."""
    query = f"""[out:json][timeout:25];
    (
      nwr(around:{radius_m},{latitude},{longitude})[\"amenity\"=\"hospital\"];
      nwr(around:{radius_m},{latitude},{longitude})[\"amenity\"=\"clinic\"];
      nwr(around:{radius_m},{latitude},{longitude})[\"amenity\"=\"police\"];
      nwr(around:{radius_m},{latitude},{longitude})[\"amenity\"=\"fire_station\"];
      nwr(around:{radius_m},{latitude},{longitude})[\"amenity\"=\"ambulance_station\"];
      nwr(around:{radius_m},{latitude},{longitude})[\"emergency\"=\"ambulance_station\"];
    );
    out center tags;"""
    endpoints = list(dict.fromkeys([endpoint, *OVERPASS_FALLBACKS]))
    payload = None
    failures = []
    for api_url in endpoints:
        try:
            response = requests.post(
                api_url,
                data={"data": query},
                headers={"User-Agent": "DisasterResponseTriagePrototype/1.0"},
                timeout=(3, 8),
            )
            response.raise_for_status()
            candidate = response.json()
            if candidate.get("remark"):
                raise requests.RequestException(candidate["remark"])
            payload = candidate
            break
        except (requests.RequestException, ValueError) as exc:
            failures.append(f"{api_url}: {exc}")
    if payload is None:
        raise requests.RequestException("All map-data servers failed. Try a smaller radius or try again later. " + " | ".join(failures))
    rows = []
    seen = set()
    for element in payload.get("elements", []):
        tags = element.get("tags", {})
        point = element.get("center", element)
        lat, lon = point.get("lat"), point.get("lon")
        if lat is None or lon is None:
            continue
        service = tags.get("amenity", tags.get("emergency", "emergency service"))
        service_label = {
            "hospital": "Hospital", "clinic": "Clinic", "police": "Police",
            "fire_station": "Fire station", "ambulance_station": "Ambulance station",
        }.get(service, "Emergency service")
        key = (element.get("type"), element.get("id"))
        if key in seen:
            continue
        seen.add(key)
        rows.append({
            "name": tags.get("name", f"Unnamed {service_label.lower()}"),
            "service": service_label,
            "latitude": float(lat),
            "longitude": float(lon),
            "phone": tags.get("contact:phone", tags.get("phone", "")),
            "distance_km": haversine_km(latitude, longitude, float(lat), float(lon)),
        })
    return pd.DataFrame(rows).sort_values("distance_km").reset_index(drop=True) if rows else pd.DataFrame(
        columns=["name", "service", "latitude", "longitude", "phone", "distance_km"]
    )


loaded = get_data()
st.sidebar.markdown("---")
st.sidebar.info("This prototype does not verify reports or automatically contact or dispatch emergency services.")

if loaded is None:
    st.warning("Upload both sample CSV files in the sidebar, or place them in the Downloads/disaster folder.")
else:
    data = loaded
    data["message"] = data["message"].fillna("").astype(str)
    st.subheader("Sample incident board")
    a, b, c = st.columns(3)
    a.metric("Sample reports", f"{len(data):,}")
    b.metric("Unverified", f"{len(data):,}")
    c.metric("Location status", "Permission based")

    search = st.text_input("Search sample reports")
    view = data
    if search.strip():
        view = view[view["message"].str.contains(search, case=False, na=False)]
    st.dataframe(view[[col for col in ["id", "message", "genre", "categories"] if col in view.columns]].head(500),
                 use_container_width=True, hide_index=True)

    st.subheader("Review a report")
    report = st.text_area("Enter report text", height=120, placeholder="Example: Several people are trapped near the damaged bridge...")
    st.subheader("Find nearby hospitals and emergency services")
    st.caption("Use the button to ask your browser for your current location. Your coordinates are sent to OpenStreetMap to look up nearby mapped services.")
    if streamlit_geolocation is None:
        st.error("Install the browser location component first: pip install streamlit-geolocation")
        location = None
    else:
        location = streamlit_geolocation()
    if isinstance(location, dict) and location.get("latitude") is not None and location.get("longitude") is not None:
        st.session_state["current_location"] = {
            "latitude": float(location["latitude"]),
            "longitude": float(location["longitude"]),
            "accuracy": location.get("accuracy"),
        }
    current_location = st.session_state.get("current_location")
    if current_location:
        st.success(f"Location received (browser-reported accuracy: {current_location.get('accuracy') or 'unknown'} m).")
        radius_km = st.slider("Search radius (km)", min_value=1, max_value=25, value=5)
        if st.button("Find nearby hospitals, SOS and police", type="primary"):
            try:
                with st.spinner("Looking up nearby OpenStreetMap services…"):
                    nearby = get_nearby_osm_services(
                        current_location["latitude"], current_location["longitude"], radius_km * 1000, OVERPASS_URL
                    )
                st.session_state["nearby_services"] = nearby
                st.session_state["nearby_location"] = current_location
            except requests.RequestException as exc:
                st.warning("OpenStreetMap's nearby-search servers are currently unavailable. You can still search these services around your current location in Google Maps:")
                st.map(pd.DataFrame([{
                    "latitude": current_location["latitude"],
                    "longitude": current_location["longitude"],
                }]))
                fallback_cols = st.columns(4)
                for column, label, query in zip(
                    fallback_cols,
                    ["Hospitals", "Police", "Fire / SOS", "Ambulance"],
                    ["hospitals", "police stations", "fire stations", "ambulance services"],
                ):
                    search_text = f"{query} near {current_location['latitude']},{current_location['longitude']}"
                    maps_url = f"https://www.google.com/maps/search/?api=1&query={quote(search_text, safe='')}"
                    column.link_button(label, maps_url, use_container_width=True)
                st.caption("Opening a search link sends your coordinates to Google Maps. Verify the result and phone number before relying on it. The app does not place calls.")
            except Exception as exc:
                st.error(f"Could not process nearby service results: {exc}")
        nearby = st.session_state.get("nearby_services")
        last_location = st.session_state.get("nearby_location")
        if nearby is not None and last_location == current_location:
            if nearby.empty:
                st.warning("No matching services were found in this radius in OpenStreetMap. Map data may be incomplete.")
            else:
                st.warning("Nearby places are map-data suggestions, not confirmation that a service is open, available, or responding.")
                st.dataframe(nearby[["name", "service", "distance_km", "phone"]].assign(
                    distance_km=lambda df: df["distance_km"].round(2)
                ), hide_index=True, use_container_width=True)
                map_points = pd.concat([
                    pd.DataFrame([{"latitude": current_location["latitude"], "longitude": current_location["longitude"]}]),
                    nearby[["latitude", "longitude"]],
                ], ignore_index=True)
                st.map(map_points, latitude="latitude", longitude="longitude")
                call_choices = nearby[nearby["phone"].fillna("").astype(str).str.strip().ne("")]
                if not call_choices.empty:
                    st.markdown("**Click-to-call** — review the number and choose whether to call:")
                    for _, facility in call_choices.iterrows():
                        phone = str(facility["phone"]).strip()
                        st.markdown(f"[{facility['service']}: {facility['name']} — {phone}](tel:{quote(phone, safe='+()-')})")
                st.caption("Map data © OpenStreetMap contributors. This app does not place calls or dispatch services.")
    else:
        st.info("Choose **Get Location** in the browser location control above and allow location access. Location works on localhost or a secure HTTPS site.")
    if st.button("Analyze report", type="primary", disabled=not report.strip()):
        if not MODEL_PATH.exists():
            st.error(f"Trained model not found at {MODEL_PATH}. Run all cells in train_model.ipynb first.")
        else:
            try:
                model_artifact = load_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime)
                suggestions = suggest_categories(report, model_artifact)
                selected = [label for label, score in suggestions if score >= 0.35]
                urgency, reasons = assess_urgency(report, selected)
                matches = difflib.get_close_matches(report, data["message"].tolist(), n=1, cutoff=0.45)
                st.warning("UNVERIFIED — AI output is a suggestion for human review.")
                left, right = st.columns(2)
                left.metric("Provisional triage", urgency)
                left.write("**Why it was flagged**")
                for reason in reasons:
                    left.write(f"• {reason}")
                right.write("**Suggested categories**")
                right.dataframe(pd.DataFrame(suggestions, columns=["Category", "Model score"]), hide_index=True, use_container_width=True)
                if matches:
                    st.write("**Possible similar sample report** (review before treating as a duplicate):")
                    st.code(matches[0])
                st.caption("No emergency services have been contacted or dispatched.")
            except Exception as exc:
                st.error(f"Could not load or use the trained model: {exc}")
