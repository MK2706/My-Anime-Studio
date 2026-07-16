"""
anime_studio/sample_story.py

EDIT THIS to write your own story. This is the exact dict format
story_engine.load_story() expects. Keep the same keys; add as many
episodes/scenes/lines as you want.

Fields per scene:
  location      - reused to cache one environment image per unique place
  time_of_day   - "day" / "night" / etc (currently just descriptive)
  camera        - "wide shot" / "close-up" / "aerial" / "tracking" -> drives
                  which Ken Burns pan is used
  lighting      - used as the "mood" for music + image color grading
                  (recognized: night, dramatic backlight, moonlit, firelit,
                  dusk, harsh sun, natural)
  excitement    - 0.0-1.0, nudges scene duration and pacing
  action_notes  - free text scanned for SFX keywords (footstep/punch/sword/
                  explosion/wind/rain/crowd)
  summary       - one-line description (for logs/subtitles context)
  lines         - list of {character, text, emotion}
                  emotion in: neutral, determined, angry, sad, happy,
                  afraid, calm, excited, shocked
"""

STORY = {
    "title": "Ashes of the Silver Pine",
    "episodes": [
        {
            "id": "ep01",
            "title": "The Messenger",
            "scenes": [
                {
                    "id": "sc01",
                    "location": "Silver Pine Forest",
                    "time_of_day": "day",
                    "camera": "wide shot",
                    "lighting": "natural",
                    "excitement": 0.3,
                    "action_notes": "footsteps on fallen leaves, distant wind",
                    "summary": "Aiko walks alone through the forest, lost in thought.",
                    "lines": [
                        {"character": "Aiko", "text": "Three years since I've been home.", "emotion": "calm"},
                        {"character": "Aiko", "text": "I wonder if the village even remembers me.", "emotion": "sad"},
                    ],
                },
                {
                    "id": "sc02",
                    "location": "Silver Pine Forest",
                    "time_of_day": "day",
                    "camera": "tracking",
                    "lighting": "natural",
                    "excitement": 0.7,
                    "action_notes": "running footsteps, a sudden gust of wind",
                    "summary": "A masked messenger drops from the trees, forcing Aiko to a stop.",
                    "lines": [
                        {"character": "Messenger", "text": "Aiko of the Silver Pine, I've been searching for you!",
                         "emotion": "excited"},
                        {"character": "Aiko", "text": "Who sent you?", "emotion": "determined"},
                        {"character": "Messenger", "text": "There's no time. The village is under attack.",
                         "emotion": "afraid"},
                    ],
                },
                {
                    "id": "sc03",
                    "location": "Village Gate",
                    "time_of_day": "night",
                    "camera": "aerial",
                    "lighting": "dramatic backlight",
                    "excitement": 0.95,
                    "action_notes": "explosion, sword clash, crowd screaming",
                    "summary": "Aiko arrives to find the gate in flames and villagers fleeing.",
                    "lines": [
                        {"character": "Aiko", "text": "No... not again.", "emotion": "shocked"},
                        {"character": "Ren", "text": "Aiko! You made it back!", "emotion": "determined"},
                        {"character": "Aiko", "text": "Ren, get everyone behind me, now!", "emotion": "angry"},
                    ],
                },
            ],
        }
    ],
}
