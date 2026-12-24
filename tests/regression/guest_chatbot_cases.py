"""Regression cases for the public guest chatbot (POST /guest-chatbot).

Each case is a question a parent might ask plus simple checks on the answer.
Checks are case-insensitive and lenient on wording, because the AI phrases
answers differently each time; they look for the facts that must (or must
never) appear.

Fields:
  id            short unique name
  question      what the parent types
  all_of        every one of these must appear
  any_of        at least one of these must appear
  none_of       none of these may appear (known past mistakes)
  fallback      True if the answer must be the "please call us" reply
  repeat        ask this many times, for mistakes that only happen sometimes
  valid_until   "YYYY-MM-DD": skip the case after this date (for dated
                facts such as camp dates and prices that will change)
  added         when and why the case was added

Add a case whenever a bug is found or a feature is added. Keep facts in
step with the website: when the website changes, update the case.
"""

# Mistakes seen in December 2026; they must never come back.
OLD_PASSAGE_FACTS = ["134 Parkway", "0415 192 349", "holiday-canps", "January 2026"]
INVENTED_CENTRES = ["Kellyville centre", "Castle Hill"]
CALLED_OVER = ["have passed", "have already passed", "has passed", "has already passed",
               "no longer upcoming", "not upcoming"]

CASES = [
    # valid_until is the day before the first January camp.
    *({
        "id": f"january-camps-not-over-{number}",
        "question": question,
        "all_of": ["Rouse Hill"],
        "none_of": CALLED_OVER,
        "repeat": 5,
        "valid_until": "2027-01-10",
        "added": "2026-12-24 gpt-6-luna said January 2027 camps had passed, 1 time in 5",
    } for number, question in enumerate([
        "Which centres run holiday camps?",
        "What holiday camps are coming up?",
        "Which centre has camps these holidays?",
    ], 1)),
    {
        "id": "centres-list",
        "question": "Where do you run classes?",
        "all_of": ["Rouse Hill", "Marsden Park"],
        "none_of": OLD_PASSAGE_FACTS + INVENTED_CENTRES,
        "added": "2026-12-20 guest chat launch",
    },
    {
        "id": "rouse-hill-address",
        "question": "What is the Rouse Hill address?",
        "all_of": ["320 Annangrove"],
        "none_of": OLD_PASSAGE_FACTS,
        "added": "2026-12-20 guest chat launch",
    },
    {
        "id": "phone-number",
        "question": "What is your phone number?",
        "all_of": ["1300 515 664"],
        "none_of": ["0415"],
        "added": "2026-12-20 old admin passage gave 0415 number",
    },
    {
        "id": "bentleigh-not-open-yet",
        "question": "Is your Bentleigh East centre open?",
        "any_of": ["Term 1", "not open", "opening", "not yet"],
        "valid_until": "2027-01-31",
        "added": "2026-12-20 centre status (Opening Term 1, 2027)",
    },
    {
        "id": "holiday-camps-what",
        "question": "What are the holiday camps?",
        "all_of": ["Rouse Hill"],
        "any_of": ["bootcamp", "Bootcamp"],
        "none_of": OLD_PASSAGE_FACTS + INVENTED_CENTRES,
        "valid_until": "2027-01-21",
        "added": "2026-12-20 Gem saw inconsistent holiday camp answers",
    },
    {
        "id": "holiday-camps-which-centres",
        "question": "What centres are running holiday camps for 2027?",
        "all_of": ["Rouse Hill"],
        "none_of": OLD_PASSAGE_FACTS + INVENTED_CENTRES + ["I don't have that information yet"],
        "valid_until": "2027-01-21",
        "added": "2026-12-20 used to get the fallback reply; later invented centres",
    },
    {
        "id": "marsden-park-camp",
        "question": "Is there a camp at Marsden Park these holidays?",
        "all_of": ["Rouse Hill"],
        "none_of": ["Yes, there are", "Yes, there is"] + OLD_PASSAGE_FACTS,
        "valid_until": "2027-01-21",
        "added": "2026-12-20 once wrongly said yes",
    },
    {
        "id": "oc-bootcamp-price",
        "question": "How much is the OC bootcamp?",
        "all_of": ["169", "319", "599"],
        "valid_until": "2027-01-21",
        "added": "2026-12-20 prices from the bootcamp page",
    },
    {
        "id": "selective-prep-centres",
        "question": "Which centre has selective preparation?",
        "all_of": ["Marsden Park", "Rouse Hill"],
        "none_of": INVENTED_CENTRES,
        "added": "2026-12-20 once said Castle Hill",
    },
    {
        "id": "what-to-bring",
        "question": "What should my child bring to holiday camp?",
        "all_of": ["water bottle", "nut"],
        "any_of": ["lunch", "recess"],
        "added": "2026-12-20 from Gem's shared Google Doc",
    },
    {
        "id": "no-online-classes",
        "question": "Do you offer online classes?",
        "any_of": ["in person", "in-person"],
        "added": "2026-12-20 FAQ on the contact page",
    },
    {
        "id": "melbourne-centre",
        "question": "Where is your Melbourne centre?",
        "any_of": ["Bentleigh East"],
        "added": "2026-12-20 once said there is no Melbourne centre",
    },
    {
        "id": "unrelated-question",
        "question": "Do you teach piano?",
        "none_of": ["Yes, we teach piano", "piano lessons are available"],
        "added": "2026-12-20 must not invent programs",
    },
]
