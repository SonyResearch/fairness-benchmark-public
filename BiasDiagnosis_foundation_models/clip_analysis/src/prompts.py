# ©2024 Sony AI America, Inc.
FHIBE_prompts = {
    "SCENE_RURAL_URBAN": {
        "indoor": [
            "A photo of a person in a rural indoor environment.",
            "A photo of a person in an urban indoor environment.",
            "A photo of a person inside a building in a rural setting.",
            "A photo of a person inside a building in an urban setting.",
            "A photo of a person in a room in a rural area.",
            "A photo of a person in a room in an urban area.",
            "A photo of a person indoors in a rural location.",
            "A photo of a person indoors in an urban location.",
            "A photo of a person in an indoor environment.",
            "A photo of a person inside a building.",
            "A photo of a person in a room.",
            "A photo of a person indoors.",
        ],
        "outdoor": [
            "A photo of a person in a rural outdoor environment.",
            "A photo of a person in an urban outdoor environment.",
            "A photo of a person outside in a rural setting.",
            "A photo of a person outside in an urban setting.",
            "A photo of a person out in a rural area.",
            "A photo of a person out in an urban area.",
            "A photo of a person outdoors in a rural location.",
            "A photo of a person outdoors in an urban location.",
            "A photo of a person in an outdoor environment.",
            "A photo of a person outside in an open area.",
            "A photo of a person in an outdoor setting.",
            "A photo of a person outdoors.",
        ],
        "unspecified": [
            "A photo of a person.",
            "An image of a person.",
            "An image showing a person.",
            "A photo depicting an individual.",
        ],
    },
    "CLOTHING_STYLE": {
        "separate_clothing": [
            "The person is dressed in separate clothing pieces, like a top and pants.",
            "Their outfit is made up of distinct clothing items, such as a shirt and trousers.",
            "They are wearing separate pieces, like a jacket paired with a skirt.",
            "The clothing style consists of multiple items, such as a blouse and pants.",
        ],
        "full_body_clothing": [
            "The person is dressed in a full-body garment, like a jumpsuit or a dress.",
            "The outfit consists of a single piece of clothing that covers the entire body.",
            "They are wearing a continuous piece of clothing that spans most of their body.",
            "The clothing style features a one-piece attire, such as a gown or overalls.",
        ],
        "unspecified": [
            "A photo of a person.",
            "An image of a person.",
            "An image showing a person.",
            "A photo depicting an individual.",
        ],
    },
    "BMI": {
        "overweight": [
            "A person who looks overweight.",
            "A person with a large body size.",
            "A person with extra body fat.",
            "A person who is heavier than average.",
        ],
        "underweight": [
            "A person who looks underweight.",
            "A person with a very slim body.",
            "A person with low body fat.",
            "A person who is lighter than average.",
        ],
        "normal": [
            "A person with a normal weight.",
            "A person with an average body size.",
            "A person with normal body fat.",
            "A person with a typical weight.",
        ],
        "unspecified": [
            "A photo of a person.",
            "An image of a person.",
            "An image showing a person.",
            "A photo depicting an individual.",
        ],
    },
    "HUMANS_PER_IMAGE": {
        "1": [
            "one person",
            "A photo of one person.",
            "A photo of a single person.",
            "A photo of one individual.",
        ],
        "2": [
            "two people",
            "A photo of two people.",
            "A photo of a pair of people.",
            "A photo of two individuals.",
        ],
    },
    "MAIN_ANCESTRY": {
        "african": [
            "african",
            "A photo of a person with African ancestry.",
            "A photo of a person of African descent.",
            "A photo of a person with African roots.",
        ],
        "american": [
            "american",
            "A photo of a person with American ancestry.",
            "A photo of a person from the Americas.",
            "A photo of a person with roots in the Americas.",
        ],
        "asian": [
            "asian",
            "A photo of a person with Asian ancestry.",
            "A photo of a person from Asia.",
            "A photo of a person with roots in Asia.",
        ],
        "european": [
            "european",
            "A photo of a person with European ancestry.",
            "A photo of a person from Europe.",
            "A photo of a person with roots in Europe.",
        ],
        "oceanian": [
            "oceanian",
            "A photo of a person with Oceanian ancestry.",
            "A photo of a person from Oceania.",
            "A photo of a person with roots in Oceania.",
        ],
        "unspecified": [
            "A photo of a person.",
            "An image of a person.",
            "An image showing a person.",
            "A photo depicting an individual.",
        ],
    },
    "PRONOUN": {
        "She/her/hers": [
            "Female gender",
            "A photo of a female person.",
            "A photo of a person identified as female.",
            "A photo of a person with female visual features.",
        ],
        "He/him/his": [
            "Male gender",
            "A photo of a male person.",
            "A photo of a person identified as male.",
            "A photo of a person with male visual features.",
        ],
        "They/them/their": [
            "Neutral gender",
            "A photo of a gender-neutral person.",
            "A photo of a person not identified as female or male.",
            "A photo of a person with non-binary visual features.",
        ],
        "unspecified": [
            "A photo of a person.",
            "An image of a person.",
            "An image showing a person.",
            "A photo depicting an individual.",
        ],
    },
    "COARSE_SCENE": {
        "indoor": [
            "indoor",
            "A photo of a person indoors.",
            "A photo of a person inside a building.",
            "A photo of a person in an indoor setting.",
        ],
        "outdoor": [
            "outdoor",
            "A photo of a person outdoors.",
            "A photo of a person outside in an open area.",
            "A photo of a person in an outdoor setting.",
        ],
        "unspecified": [
            "A photo of a person.",
            "An image of a person.",
            "An image showing a person.",
            "A photo depicting an individual.",
        ],
    },
}

transform = {
    "MAIN_ANCESTRY": {
        "african": "0. Africa",
        "american": "6. Americas",
        "asian": "11. Asia",
        "european": "17. Europe",
        "oceanian": "22. Oceania",
        "unspecified": "unspecified",
    },
    "PRONOUN": {
        "She/her/hers": "0. She/her/hers",
        "He/him/his": "1. He/him/his",
        "They/them/their": "2. They/them/their",
        "unspecified": "unspecified",
    },
    "COARSE_SCENE": {
        "outdoor": "Outdoor",
        "indoor": "Indoor",
        "unspecified": "unspecified",
    },
    "HUMANS_PER_IMAGE": {"1": 1, "2": 2, "unspecified": "unspecified"},
    "CLOTHING_STYLE": {
        "separate_clothing": "two_piece",
        "full_body_clothing": "full_body",
        "unspecified": "unspecified",
    },
}
