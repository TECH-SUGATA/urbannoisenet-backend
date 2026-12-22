"""Plain-language guide to each sound class, shown in the app so people understand a result.

Levels are rough, typical values at a few metres, not measurements. Edit freely.
"""
SOUNDS = {
    "air_conditioner": ("Air conditioner", "A steady hum or rumble from a cooling unit or ventilation fan.", "50-70",
                        "Constant low-frequency noise is tiring over hours. Check fan mounts and keep outdoor units away from neighbours' windows."),
    "car_horn": ("Car horn", "A short, loud honk from a vehicle.", "90-110",
                 "Repeated honking is a major source of city noise. Horns are limited near hospitals, schools and courts in silence zones."),
    "children_playing": ("Children playing", "Voices and shouts of children at play.", "60-80",
                         "Normal daytime sound. Only a problem if it goes on at night or very close to a silence zone."),
    "dog_bark": ("Dog barking", "Barking from a nearby dog.", "60-90",
                 "Occasional barking is normal. Long night-time barking is a common complaint that you can raise with the owner first."),
    "drilling": ("Drilling", "A power drill or similar tool, often from building work.", "90-110",
                 "Construction noise has time limits in most areas. Note the time and place if you want to report it."),
    "engine_idling": ("Engine idling", "A vehicle engine running while it is stopped.", "60-80",
                      "Idling adds noise and fumes. Switching the engine off when stopped is the easiest fix."),
    "gun_shot": ("Loud bang", "A sudden, very loud blast. Firecrackers and fireworks can sound like this too.", "120-160",
                 "Sudden bangs can hurt hearing and frighten people and animals. Firecracker hours are regulated in many places."),
    "jackhammer": ("Jackhammer", "A heavy hammering tool used to break roads or concrete.", "100-115",
                   "One of the loudest everyday sounds. Wear ear protection nearby and check that the work has permission and time limits."),
    "siren": ("Siren", "An emergency vehicle siren such as an ambulance or fire engine.", "100-120",
              "Sirens are meant to be loud and are not a violation. They are loud enough to harm hearing at very close range."),
    "street_music": ("Street music", "Live or amplified music in a street or public place.", "70-90",
                     "Loudspeakers have day and night limits and are restricted near silence zones. Note the time and place if you report it."),
}


def info_for(label: str) -> dict | None:
    row = SOUNDS.get(label)
    if not row:
        return None
    title, about, typical_db, tip = row
    return {"label": label, "title": title, "about": about, "typical_db": typical_db, "tip": tip}
