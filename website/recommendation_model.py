# recommendation_model.py

def generate_recommendation(diagnosis, description):
    diagnosis = diagnosis.lower()

    # If normal → reassurance
    if "normal" in diagnosis:
        return (
            "Your scalp appears normal. "
            "If you are still experiencing discomfort, consider gentle shampooing, "
            "avoiding harsh chemicals, and monitoring symptoms. "
            "Seek medical advice if irritation increases or persists."
        )

    # For Folliculitis → combine diagnosis + symptom description
    if "folliculitis" in diagnosis:
        base = [
            "Your scalp image suggests folliculitis.",
            "Here are some recommendations:"
        ]

        rec = [
            "- Use a gentle antibacterial shampoo 2–3 times a week.",
            "- Avoid scratching or picking to prevent infection.",
            "- Keep the scalp clean and avoid heavy oils or hair products.",
            "- Apply warm compresses to reduce inflammation.",
            "- Avoid sharing combs, caps, pillowcases, and towels."
        ]

        # Tailored responses if user described symptoms
        if description:
            if "itch" in description:
                rec.append("- Since you mentioned itching, consider using an anti-itch lotion or hydrocortisone (1%) temporarily.")
            if "pain" in description or "hurt" in description:
                rec.append("- Pain can indicate deeper follicle inflammation. Warm compresses + avoiding tight headwear is recommended.")
            if "pus" in description or "white" in description:
                rec.append("- Presence of pus suggests bacterial infection; a topical antibiotic (e.g., mupirocin) may help.")
            if "burn" in description:
                rec.append("- Burning sensation can indicate irritation; avoid chemical products and heat styling.")
            if "weeks" in description or "long" in description or "months" in description:
                rec.append("- Since symptoms have lasted a long time, consider consulting a dermatologist.")

        finish = [
            "",
            "⚠️ You should see a dermatologist if:",
            "- Symptoms worsen or spread",
            "- Pus-filled bumps increase",
            "- Severe pain or fever develops",
            "- No improvement after 1–2 weeks"
        ]

        return "\n".join(base + rec + finish)

    return "No valid diagnosis received."
