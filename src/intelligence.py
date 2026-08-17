import numpy as np
import pandas as pd

EVENT_WEIGHTS = {
    "EXPOSED": 0.10,
    "APPROACHED": 0.15,
    "DWELL": 0.25,
    "INTERACTED_PROXY": 0.30,
    "DEEP_DWELL": 0.20,
}

def aggregate_events(events):
    if not events:
        return pd.DataFrame(columns=[
            "zone_id","exposure","approach","dwell","interaction",
            "deep_dwell","unique_tracks","avg_dwell_s","intent_score"
        ])

    df = pd.DataFrame(events)
    rows = []

    for zone_id, g in df.groupby("zone_id"):
        c = g["event_type"].value_counts()
        tracks = int(g["track_id"].nunique())
        avg_dwell = float(g.loc[g["dwell_s"] > 0, "dwell_s"].mean()) if (g["dwell_s"] > 0).any() else 0.0

        raw = sum(float(c.get(k, 0)) * w for k, w in EVENT_WEIGHTS.items())
        denom = max(1.0, tracks * sum(EVENT_WEIGHTS.values()))
        intent = float(np.clip(100 * raw / denom, 0, 100))

        rows.append({
            "zone_id": zone_id,
            "exposure": int(c.get("EXPOSED", 0)),
            "approach": int(c.get("APPROACHED", 0)),
            "dwell": int(c.get("DWELL", 0)),
            "interaction": int(c.get("INTERACTED_PROXY", 0)),
            "deep_dwell": int(c.get("DEEP_DWELL", 0)),
            "unique_tracks": tracks,
            "avg_dwell_s": round(avg_dwell, 2),
            "intent_score": round(intent, 1),
        })

    return pd.DataFrame(rows).sort_values("intent_score", ascending=False)

def attach_business_data(metrics, business):
    if metrics.empty:
        return metrics

    out = metrics.merge(business, left_on="zone_id", right_on="entity_id", how="left")
    out["stock"] = out["stock"].fillna(0)
    out["conversion_count"] = out["conversion_count"].fillna(0)
    out["conversion_rate"] = np.where(
        out["interaction"] > 0,
        100.0 * out["conversion_count"] / out["interaction"],
        0.0,
    )
    return out

def recommendations(df, cfg):
    out = []
    if df.empty:
        return out

    for _, r in df.iterrows():
        name = r.get("entity_name") or r["zone_id"]
        intent = float(r.get("intent_score", 0))
        stock = float(r.get("stock", 0))
        conv = float(r.get("conversion_rate", 0))

        if intent >= 65 and stock <= 10:
            out.append({
                "severity": "HIGH",
                "entity": name,
                "reason": f"High intent ({intent:.0f}/100) and low stock ({stock:.0f}).",
                "action": cfg.recommendations.get("high_intent_low_stock", "Review availability."),
            })
        elif intent >= 60 and conv < 15:
            out.append({
                "severity": "MEDIUM",
                "entity": name,
                "reason": f"High engagement, low conversion proxy ({conv:.1f}%).",
                "action": cfg.recommendations.get("high_dwell_low_conversion", "Review friction."),
            })
        elif intent >= 55:
            out.append({
                "severity": "INFO",
                "entity": name,
                "reason": f"Engagement is elevated ({intent:.0f}/100).",
                "action": cfg.recommendations.get("high_engagement", "Monitor zone."),
            })
    return out
