import json
from pathlib import Path

kb_path = Path("data/indian_cultural_kb.json")
data = json.loads(kb_path.read_text(encoding="utf-8-sig")) if kb_path.exists() else {"entries": []}
existing = {e["term"].lower() for e in data.get("entries", [])}

new_items = [
    ("Jugaad", "Indian Street Smarts", "Frugal improvised workaround to solve an everyday problem humorously."),
    ("Log kya kahenge", "Family & Social Pressure", "Classic Indian parental refrain 'What will people say?' mocking external validation."),
    ("Chai pe charcha", "Everyday Indian Socializing", "Casual tea-stall banter debating politics, cricket, and life advice."),
    ("Goa trip plan", "Friendship & Youth Humor", "Universally doomed group chat plan to visit Goa that never happens."),
    ("Shaadi kab kar rahe ho", "Family & Relatives", "Inescapable wedding interrogation by aunties and uncles at family gatherings."),
    ("Rishtedar aunties", "Family & Relatives", "Nosey relatives tracking exam marks, salaries, and marriage prospects."),
    ("Papa ki pari", "Internet Slang", "Sarcastic Indian meme trope mocking pampered behavior or reckless scooter riding."),
    ("Sakht launda", "Stand-up & Slang", "Zakir Khan's persona of a tough guy who inevitably melts at slight attention."),
    ("Abba nahi manenge", "Bollywood Meme", "3 Idiots dialogue used whenever parents will reject a risky idea."),
    ("Aayein baingan", "Viral Indian Meme", "Viral reaction expressing pure confusion during an interview or exam."),
    ("Binod", "Viral Indian Meme", "Absurdist comment-section meme where a single name becomes a punchline."),
    ("Rasode mein kaun tha", "TV Serial Meme", "Dramatic soap-opera interrogation remixed into an iconic pop-culture punchline."),
    ("Pawri ho rahi hai", "Viral Indian Meme", "Humorous parody of South Asian elitist accent and casual partying."),
    ("Moye moye", "Viral Audio & Irony", "Tragicomic soundtrack cue punctuating sudden misfortune or embarrassment."),
    ("Khatam tata bye bye", "Viral Meme", "Viral speech clip signaling instant failure or defeat."),
    ("Control Uday control", "Bollywood Meme", "Welcome catchphrase used when someone is barely holding back anger."),
    ("Seh lenge thoda", "Bollywood Meme", "Deadpan acceptance of minor suffering or humiliation."),
    ("Utha le re baba", "Bollywood Meme", "Hera Pheri plea to the heavens when surrounded by chaos."),
    ("Paisa hi paisa hoga", "Bollywood Meme", "Hera Pheri scheming pose mocking get-rich-quick delusions."),
    ("25 din mein paisa double", "Bollywood Meme", "Laxmi Chit Fund scam trope mocking unrealistic financial promises."),
    ("Choti bacchi ho kya", "Bollywood Meme", "Sarcastic line used when someone acts naive."),
    ("Beta tumse na ho payega", "Bollywood Meme", "Gangs of Wasseypur deadpan dismissal of someone's capability."),
    ("Apna time aayega", "Bollywood & Hustle", "Gully Boy anthem quoted ironically during minor struggle."),
    ("All is well", "Bollywood Meme", "3 Idiots mantra chanted to calm panic when everything is falling apart."),
    ("Parampara pratishtha anushasan", "Bollywood Meme", "Mohabbatein line used to mock overly rigid rules at home or office."),
    ("Tareekh pe tareekh", "Bollywood Meme", "Sunny Deol courtroom outburst used when deadlines keep getting delayed."),
    ("Mogambo khush hua", "Bollywood Villain Trope", "Villain catchphrase used playfully when a petty scheme succeeds."),
    ("Picture abhi baaki hai mere dost", "Bollywood Meme", "Om Shanti Om line warning that chaos isn't over yet."),
    ("Corporate majdoor", "Corporate Humor", "Hinglish term for overworked employees surviving on appraisals and emails."),
    ("Monday blues & appraisal", "Corporate Humor", "IT/corporate joke contrasting heavy workload with tiny salary increments."),
    ("HR rangoli competition", "Corporate Humor", "Satire mocking HR organizing rangoli games instead of raises."),
    ("LinkedIn gyan", "Corporate & Social Media", "Parody of overly dramatic motivational stories posted on LinkedIn."),
    ("IIT JEE & Kota factory", "Academic Humor", "Darkly comic tropes around coaching pressure and hostel food."),
    ("Last benchers", "College Humor", "Back-row students known for witty commentary and last-night exam prep."),
    ("One night batting", "College Exam Humor", "Studying the entire semester syllabus the night before an exam."),
    ("Proxy attendance", "College Humor", "Answering roll call on behalf of an absent friend."),
    ("Hostel mess ka khana", "Hostel Humor", "Universal joke about watery dal and rubbery rotis in hostels."),
    ("Delhi metro kalesh", "Urban Humor", "Viral commuter arguments over seats inside the Delhi Metro."),
    ("Bangalore traffic & landlord", "Urban Humor", "Jokes about Silk Board traffic and Bengaluru landlords demanding startup pitches."),
    ("Mumbai spirit & local train", "Urban Humor", "Satire on crowded local trains and monsoon waterlogging."),
    ("Auto bhaiya meter", "Urban Humor", "Negotiating fares with auto drivers claiming broken meters.")
]
new_items += [
    ("IPL & gully cricket", "Cricket Humor", "Backyard cricket rules like one-tip one-hand out."),
    ("RCB Ee Sala Cup Namde", "Cricket Meme", "Good-natured banter around RCB fans' eternal optimism."),
    ("Thala for a reason", "Cricket Meme", "Viral meme attributing any occurrence of number 7 to MS Dhoni."),
    ("Chai biscuit dunk", "Everyday Humor", "Heartbreak when a Parle-G biscuit breaks and sinks into hot chai."),
    ("Free dhaniya mirchi", "Market Humor", "Demanding free coriander and green chilies after buying vegetables."),
    ("Mummy ki chappal", "Family Humor", "Legendary accuracy of an Indian mother's flying slipper."),
    ("Subah jaldi utho", "Parental Advice", "Parents blaming every illness or exam score on waking up late."),
    ("Tupperware dabba", "Household Humor", "High-stakes mission of never losing your mother's Tupperware box."),
    ("Barat dance & fufa ji", "Wedding Humor", "Grumpy uncle (fufa ji) offended over minor wedding catering details."),
    ("Sarkari daftar lunch time", "Bureaucracy Satire", "Government clerks perpetually saying come after lunch time."),
    ("Kuch bhi", "Hinglish Sarcasm", "Incredulous exclamation dismissing an absurd claim."),
    ("Heavy driver", "Viral Meme", "Sarcastic praise for pulling off an absurdly lucky maneuver."),
    ("Gajab bejjati hai", "Panchayat Meme", "Iconic Panchayat dialogue expressing deadpan humiliation."),
    ("Dekh raha hai Binod", "Panchayat Meme", "Catchphrase pointing out subtle hypocrisy or clever manipulation."),
    ("Chacha vidhayak hain humare", "Political Flex", "Comic boast claiming political connections to escape minor trouble."),
    ("So beautiful so elegant", "Viral Reel Trend", "Just looking like a wow—viral catchphrase complimenting anything."),
    ("Daya darwaza tod do", "CID Meme", "ACP Pradyuman's dramatic command applied to simple locks."),
    ("Kuch toh gadbad hai Daya", "CID Meme", "Suspicious detective trope applied to everyday white lies."),
    ("Jethalal & Babita ji", "TMKOC Reference", "Taarak Mehta sitcom comedy tropes involving Jethalal's awkwardness."),
    ("KBC lock kiya jaye", "Game Show Parody", "Amitabh Bachchan's KBC phrasing used for trivial everyday choices."),
    ("Shark Tank doglapan", "Startup Parody", "Ashneer Grover's catchphrase calling out hypocrisy."),
    ("Main toh thak gayi bhaisahab", "Khichdi Meme", "Hansa Parekh's iconic lazy excuse from Khichdi."),
    ("Maya Sarabhai middle class", "Sarabhai vs Sarabhai", "Snobbish high-society sarcasm mocking middle-class habits."),
    ("Udhaar wapas maangna", "Friendship Humor", "Awkward diplomacy of asking a friend to return borrowed money."),
    ("Biryani mein elaichi", "Food Humor", "Universal trauma of biting into a whole cardamom pod in biryani."),
    ("Soan papdi Diwali", "Festival Humor", "Eternal recycling of one Soan Papdi box across households."),
    ("Phone mein games hain", "Kid Trope", "Dreaded question from younger cousins demanding games on your phone."),
    ("Viva mein blank", "College Humor", "Sitting silently in front of an external examiner hoping for mercy."),
    ("Wi-Fi router restart", "Desi Tech Support", "Turning router off and on as universal cure for internet issues."),
    ("Old t-shirt pocha", "Household Humor", "Lifecycle of an Indian t-shirt ending as a floor mop (pocha)."),
    ("AC aur pankha saath mein", "Household Humor", "Running AC alongside ceiling fan to save electricity."),
    ("Barish aur pakode", "Monsoon Humor", "Pavlovian reflex to demand chai and pakodas when it rains."),
    ("Ola Uber cancel", "Commute Humor", "Drivers calling to ask destination before cancelling."),
    ("Sarcastic ji haan", "Hinglish Pragmatics", "Polite 'Ji haan bilkul' delivered with deadpan irony."),
    ("Arey bhai bhai bhai", "Viral Exclamation", "Excited reaction to an unexpected twist or savage comeback.")
]

idx = len(data["entries"]) + 1
for term, cat, exp in new_items:
    if term.lower() not in existing:
        data["entries"].append({"id": f"kb_{idx:03d}", "term": term, "category": cat, "explanation": exp})
        idx += 1

kb_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"EXPANDED STAGE 7 KB: {len(data['entries'])} total entries saved in {kb_path}")
