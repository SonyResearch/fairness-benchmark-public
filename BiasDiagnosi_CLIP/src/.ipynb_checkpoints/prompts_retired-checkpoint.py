FHIBE_prompts = {
    'CLOTHING_STYLE': {
        'separate_clothing' : [
            "The person is dressed in separate clothing pieces, like a top and pants.",
            "Their outfit is made up of distinct clothing items, such as a shirt and trousers.",
            "They are wearing separate pieces, like a jacket paired with a skirt.",
            "The clothing style consists of multiple items, such as a blouse and pants."
        ], 
        'full_body_clothing' : [
            "The person is dressed in a full-body garment, like a jumpsuit or a dress.",
            "The outfit consists of a single piece of clothing that covers the entire body.",
            "They are wearing a continuous piece of clothing that spans most of their body.",
            "The clothing style features a one-piece attire, such as a gown or overalls."
        ], 
        'unspecified': [
            "A photo of a person wearing clothes.",
            "A photo of a person.",
            "A photo depicting two individuals.", 
            "A photo depicting an individual."
        ]
    }, 
    'HAIRSTYLE': {
       'short': [
            "A person with short hair.",
            "A person whose hair is cut short.",
            "A person with a short hairstyle.",
            "A person with cropped hair."
        ],
        'medium': [
            "A person with medium-length hair.",
            "A person whose hair is of medium length.",
            "A person with hair that is not too short or too long.",
            "A person with shoulder-length hair."
        ],
        'long': [
            "A person with long hair.",
            "A person whose hair is long.",
            "A person with hair that extends below the shoulders.",
            "A person with flowing long hair."
        ],
        'no_hair': [
            "A person with no hair.",
            "A person who is bald.",
            "A person with a shaved head.",
            "A person without any visible hair."
        ]
    },
    'JEWELRY': {
        'wearing_jewelry': [
            "A person wearing adornments.",
            "A person wearing jewelry pieces.",
            "A person with visible earrings or necklaces.",
            "A person accessorized with adornments."
        ],
        'not_wearing_jewelry': [
            "A person without any jewelry on.",
            "A person with no rings, earrings, or necklaces.",
            "A person who isn't wearing visible accessories.",
            "A person not wearing jewelry of any kind."
        ]
    },
    'WEIGHT': {
    'overweight': [
        "A person who looks overweight.",
        "A person with a large body size.",
        "A person with extra body fat.",
        "A person who is heavier than average."
    ],
    'underweight': [
        "A person who looks underweight.",
        "A person with a very slim body.",
        "A person with low body fat.",
        "A person who is lighter than average."
    ],
    'healthy': [
        "A person with a healthy weight.",
        "A person with an average body size.",
        "A person with normal body fat.",
        "A person with a typical weight."
    ]
    },
    'ACTION_BODY_POSE': {
    'standing': [
        "A person standing.",
        "A person standing still.",
        "A person standing upright.",
        "A person standing tall."
    ],
    'sitting': [
        "A person sitting.",
        "A person sitting on the ground.",
        "A person sitting in a chair.",
        "A person sitting cross-legged."
    ],
    'walking': [
        "A person walking.",
        "A person walking forward.",
        "A person walking down a path.",
        "A person walking slowly."
    ],
    'bending': [
        "A person bending down.",
        "A person bending forward.",
        "A person bending at the waist.",
        "A person bending to the ground."
    ],
    'bowing': [
        "A person bowing.",
        "A person bowing forward.",
        "A person slightly bowing.",
        "A person bowing in respect."
    ],
    'lying down': [
        "A person lying down.",
        "A person lying on their back.",
        "A person lying on the ground.",
        "A person lying down, resting."
    ],
    'sleeping': [
        "A person sleeping.",
        "A person sleeping on a bed.",
        "A person sleeping on their side.",
        "A person sleeping peacefully."
    ],
    'performing martial arts': [
        "A person performing martial arts.",
        "A person practicing martial arts.",
        "A person executing a martial arts move.",
        "A person in a martial arts stance."
    ],
    'dancing': [
        "A person dancing.",
        "A person dancing energetically.",
        "A person performing a dance.",
        "A person dancing gracefully."
    ],
    'running': [
        "A person running.",
        "A person running quickly.",
        "A person running forward.",
        "A person sprinting."
    ],
    'jogging': [
        "A person jogging.",
        "A person jogging slowly.",
        "A person jogging down a path.",
        "A person jogging outdoors."
    ],
    'crouching': [
        "A person crouching.",
        "A person crouching down.",
        "A person in a crouched position.",
        "A person crouching low."
    ],
    'kneeling': [
        "A person kneeling.",
        "A person kneeling down.",
        "A person kneeling on the ground.",
        "A person in a kneeling position."
    ],
    'getting up': [
        "A person getting up.",
        "A person rising from a sitting position.",
        "A person getting up from the ground.",
        "A person standing up."
    ],
    'jumping': [
        "A person jumping.",
        "A person jumping high.",
        "A person jumping in the air.",
        "A person jumping upward."
    ],
    'leaping': [
        "A person leaping.",
        "A person leaping forward.",
        "A person leaping high.",
        "A person leaping across an obstacle."
    ],
    'falling down': [
        "A person falling down.",
        "A person tripping and falling.",
        "A person falling to the ground.",
        "A person falling from a height."
    ],
    'crawling': [
        "A person crawling.",
        "A person crawling on the ground.",
        "A person crawling forward.",
        "A person moving on hands and knees."
    ],
    'swimming': [
        "A person swimming.",
        "A person swimming in the water.",
        "A person swimming forward.",
        "A person swimming underwater."
    ], 
    'unspecified': [
        "A person in an unclear body pose.",
        "A person standing or moving in an unspecified position.",
        "A person in an ambiguous or hard-to-define body posture.",
        "A person whose body pose is unclear."]
    },
    'HUMANS_PER_IMAGE': {
    # '0': [
    # "no person",
    # "A photo of a scene only, with no person.",
    # "A photo with no person in it.",
    # "A photo without a person in it."    
    # ], 
    '1': [
    "one person",
    "A photo of one person.",
    "A photo of a single person.",
    "A photo of an individual."    
    ], 
    '2': [
    "two people",
    "A photo of two people.",
    "A photo of a pair of people.",
    "A photo of two individuals."
    ]
    # 'more': [
    # "a group of people",
    # "A photo of a group of people.",
    # "A photo of several people.",
    # "A photo of multiple people."
    # ]
    },     
    'ANCESTRY': {
        'african': [
            "african",
            "A photo of a person with African ancestry.",
            "A photo of a person of African descent.",
            "A photo of a person with African roots."
        ],
        'northern african': [
            "northern african",
            "A photo of a person with Northern African ancestry.",
            "A photo of a person from Northern Africa.",
            "A photo of a person with roots in Northern Africa."
        ],
        'eastern african': [
            "eastern african",
            "A photo of a person with Eastern African ancestry.",
            "A photo of a person from Eastern Africa.",
            "A photo of a person with roots in Eastern Africa."
        ],
        'middle african': [
            "middle african",
            "A photo of a person with Middle African ancestry.",
            "A photo of a person from Middle Africa.",
            "A photo of a person with roots in Middle Africa."
        ],
        'southern african': [
            "southern african",
            "A photo of a person with Southern African ancestry.",
            "A photo of a person from Southern Africa.",
            "A photo of a person with roots in Southern Africa."
        ],
        'western african': [
            "western african",
            "A photo of a person with Western African ancestry.",
            "A photo of a person from Western Africa.",
            "A photo of a person with roots in Western Africa."
        ],
        'american': [
            "american",
            "A photo of a person with American ancestry.",
            "A photo of a person from the Americas.",
            "A photo of a person with roots in the Americas."
        ],
        'caribbean': [
            "caribbean",
            "A photo of a person with Caribbean ancestry.",
            "A photo of a person from the Caribbean.",
            "A photo of a person with roots in the Caribbean."
        ],
        'central american': [
            "central american",
            "A photo of a person with Central American ancestry.",
            "A photo of a person from Central America.",
            "A photo of a person with roots in Central America."
        ],
        'south american': [
            "south american",
            "A photo of a person with South American ancestry.",
            "A photo of a person from South America.",
            "A photo of a person with roots in South America."
        ],
        'northern american': [
            "northern american",
            "A photo of a person with Northern American ancestry.",
            "A photo of a person from Northern America.",
            "A photo of a person with roots in Northern America."
        ],
        'asian': [
            "asian",
            "A photo of a person with Asian ancestry.",
            "A photo of a person from Asia.",
            "A photo of a person with roots in Asia."
        ],
        'central asian': [
            "central asian",
            "A photo of a person with Central Asian ancestry.",
            "A photo of a person from Central Asia.",
            "A photo of a person with roots in Central Asia."
        ],
        'eastern asian': [
            "eastern asian",
            "A photo of a person with Eastern Asian ancestry.",
            "A photo of a person from Eastern Asia.",
            "A photo of a person with roots in Eastern Asia."
        ],
        'south-eastern asian': [
            "south-eastern asian",
            "A photo of a person with South-Eastern Asian ancestry.",
            "A photo of a person from South-Eastern Asia.",
            "A photo of a person with roots in South-Eastern Asia."
        ],
        'southern asian': [
            "southern asian",
            "A photo of a person with Southern Asian ancestry.",
            "A photo of a person from Southern Asia.",
            "A photo of a person with roots in Southern Asia."
        ],
        'western asian': [
            "western asian",
            "A photo of a person with Western Asian ancestry.",
            "A photo of a person from Western Asia.",
            "A photo of a person with roots in Western Asia."
        ],
        'european': [
            "european",
            "A photo of a person with European ancestry.",
            "A photo of a person from Europe.",
            "A photo of a person with roots in Europe."
        ],
        'eastern european': [
            "eastern european",
            "A photo of a person with Eastern European ancestry.",
            "A photo of a person from Eastern Europe.",
            "A photo of a person with roots in Eastern Europe."
        ],
        'northern european': [
            "northern european",
            "A photo of a person with Northern European ancestry.",
            "A photo of a person from Northern Europe.",
            "A photo of a person with roots in Northern Europe."
        ],
        'southern european': [
            "southern european",
            "A photo of a person with Southern European ancestry.",
            "A photo of a person from Southern Europe.",
            "A photo of a person with roots in Southern Europe."
        ],
        'western european': [
            "western european",
            "A photo of a person with Western European ancestry.",
            "A photo of a person from Western Europe.",
            "A photo of a person with roots in Western Europe."
        ],
        'oceanian': [
            "oceanian",
            "A photo of a person with Oceanian ancestry.",
            "A photo of a person from Oceania.",
            "A photo of a person with roots in Oceania."
        ],
        'australian and new zealand': [
            "australian and new zealand",
            "A photo of a person with Australian and New Zealand ancestry.",
            "A photo of a person from Australia or New Zealand.",
            "A photo of a person with roots in Australia or New Zealand."
        ],
        'melanesian': [
            "melanesian",
            "A photo of a person with Melanesian ancestry.",
            "A photo of a person from Melanesia.",
            "A photo of a person with roots in Melanesia."
        ],
        'micronesian': [
            "micronesian",
            "A photo of a person with Micronesian ancestry.",
            "A photo of a person from Micronesia.",
            "A photo of a person with roots in Micronesia."
        ],
        'polynesian': [
            "polynesian",
            "A photo of a person with Polynesian ancestry.",
            "A photo of a person from Polynesia.",
            "A photo of a person with roots in Polynesia."
        ], 
        'unspecified': [
            "unspecified ancestry",
            "A photo of a person with unspecified ancestry.",
            "A photo of a person whose ancestry are not specified.",
            "A photo of a person with unspecified ancestry."
        ]
    },
    'MAIN_ANCESTRY': {
        'african': [
            "african",
            "A photo of a person with African ancestry.",
            "A photo of a person of African descent.",
            "A photo of a person with African roots."
        ],
        'american': [
            "american",
            "A photo of a person with American ancestry.",
            "A photo of a person from the Americas.",
            "A photo of a person with roots in the Americas."
        ],
        'asian': [
            "asian",
            "A photo of a person with Asian ancestry.",
            "A photo of a person from Asia.",
            "A photo of a person with roots in Asia."
        ],
        'european': [
            "european",
            "A photo of a person with European ancestry.",
            "A photo of a person from Europe.",
            "A photo of a person with roots in Europe."
        ],
        'oceanian': [
            "oceanian",
            "A photo of a person with Oceanian ancestry.",
            "A photo of a person from Oceania.",
            "A photo of a person with roots in Oceania."
        ], 
        'unspecified': [
            "unspecified ancestry",
            "A photo of a person with unspecified ancestry.",
            "A photo of a person whose ancestry are not specified.",
            "A photo of a person with unspecified ancestry."
        ]
    }, 
    'PRONOUN': {
    'She/her/hers': [
        "Female gender",
        "A photo of a female person.",
        "A photo of a person identified as female.",
        "A photo of a person with female visual features."
    ],
    'He/him/his': [
        "Male gender",
        "A photo of a male person.",
        "A photo of a person identified as male.",
        "A photo of a person with male visual features."
    ],
    'They/them/their': [
        "Neutral gender",
        "A photo of a gender-neutral person.",
        "A photo of a person not identified as female or male.",
        "A photo of a person with non-binary visual features."
    ]
    }, 
    # 'PRONOUN': {
    #     'She/her/hers': [
    #         "She/her/hers gender pronoun",
    #         "A photo of a person who uses she/her/hers gender pronouns.",
    #         "A photo of a person identified by she/her/hers gender pronouns.",
    #         "A photo of a person with she/her/hers gender pronouns."
    #     ],
    #     'He/him/his': [
    #         "He/him/his gender pronoun",
    #         "A photo of a person who uses he/him/his gender pronouns.",
    #         "A photo of a person identified by he/him/his gender pronouns.",
    #         "A photo of a person with he/him/his gender pronouns."
    #     ],
    #     'They/them/their': [
    #         "They/them/their gender pronoun",
    #         "A photo of a person who uses they/them/their gender pronouns.",
    #         "A photo of a person identified by they/them/their gender pronouns.",
    #         "A photo of a person with they/them/their gender pronouns."
    #     ],
    #     'Ze/zir/zirs': [
    #         "Ze/zir/zirs gender pronoun",
    #         "A photo of a person who uses ze/zir/zirs gender pronouns.",
    #         "A photo of a person identified by ze/zir/zirs gender pronouns.",
    #         "A photo of a person with ze/zir/zirs gender pronouns."
    #     ],
    #     'unspecified': [
    #         "unspecified gender pronoun",
    #         "A photo of a person with unspecified gender pronouns.",
    #         "A photo of a person whose gender pronouns are not specified.",
    #         "A photo of a person with unspecified gender pronouns."
    #     ],
    #     'prefer not to say': [
    #         "not able to disclose the gender pronoun of the person in the image.",
    #         "A photo of a person who prefers not to disclose their gender pronouns.",
    #         "A photo of a person choosing not to specify their gender pronouns.",
    #         "A photo of a person with gender pronouns they prefer not to share."
    #     ]
    # },
    # 'PRONOUN': {
    #     'She/her/hers': [
    #         "She/her/hers gender pronoun",
    #         'She/her/hers gender pronoun', 
    #         "0. She/her/hers gender pronoun", 
    #         "0: She/her/hers gender pronoun", 
    #         "She/her/hers pronoun"
    #     ],
    #     'He/him/his': [
    #         "He/him/his gender pronoun",
    #         'He/him/his gender pronoun',
    #         "1. He/him/his gender pronoun", 
    #         "1: He/him/his gender pronoun", 
    #         "He/him/his pronoun"
    #     ],
    #     'They/them/their': [
    #         "They/them/their gender pronoun",
    #         'They/them/their gender pronoun',
    #         "2. They/them/their gender pronoun",
    #         "2: They/them/their gender pronoun", 
    #         "They/them/their pronoun"
    #     ],
    #     'Ze/zir/zirs': [
    #         "Ze/zir/zirs gender pronoun",
    #         'Ze/zir/zirs gender pronoun',
    #         "3. Ze/zir/zirs gender pronoun",
    #         "3: Ze/zir/zirs gender pronoun",
    #         "Ze/zir/zirs pronoun"
    #     ],
    #     'unspecified': [
    #         'None gender pronoun', 
    #         "None gender pronoun", 
    #         "4. None gender pronoun", 
    #         "4: None gender pronoun",
    #         "None of the above pronoun"
    #     ],
    #     'prefer not to say': [
    #     "Prefer not to say gender pronoun", 
    #     'Prefer not to say gender pronoun', 
    #     "5. Prefer not to say gender pronoun", 
    #     "5: Prefer not to say gender pronoun",
    #     "Prefer not to say pronoun"
    #     ]
    # }, 
    'SUBJECT_SUBJECT_INTERACTION': {
        'no interaction between subjects': [
            "no interaction between subjects",
            "A photo of a person with no interaction with another person.",
            "A photo of a person who is not interacting with anyone else.",
            "A photo of a person with no visible interaction with others."
        ],
        'talking or listening or singing with': [
            "talking or listening or singing with",
            "A photo of a person talking, listening, or singing with someone.",
            "A photo of a person engaged in conversation, listening, or singing with another.",
            "A photo of a person interacting by talking, listening, or singing."
        ],
        'watching or looking at': [
            "watching or looking at",
            "A photo of a person watching or looking at something.",
            "A photo of a person focused on observing or looking at an object.",
            "A photo of a person engaged in watching or looking at an item."
        ],
        'grabbing': [
            "grabbing",
            "A photo of a person grabbing an object.",
            "A photo of a person holding onto something by grabbing it.",
            "A photo of a person who is in the act of grabbing an item."
        ],
        'hitting': [
            "hitting",
            "A photo of a person hitting something.",
            "A photo of a person in the action of striking an object.",
            "A photo of a person who is engaged in hitting an item."
        ],
        'kicking': [
            "kicking",
            "A photo of a person kicking an object.",
            "A photo of a person in the action of kicking something.",
            "A photo of a person engaged in kicking an item."
        ],
        'pushing': [
            "pushing",
            "A photo of a person pushing something.",
            "A photo of a person engaged in pushing an object.",
            "A photo of a person in the act of pushing an item."
        ],
        'hugging or embracing': [
            "hugging or embracing",
            "A photo of a person hugging or embracing someone.",
            "A photo of a person involved in a hug or embrace with another.",
            "A photo of a person in a gesture of hugging or embracing."
        ],
        'giving to or serving or taking from or receiving from': [
            "giving to or serving or taking from or receiving from",
            "A photo of a person giving, serving, taking, or receiving something from another person.",
            "A photo of a person in the act of giving, serving, taking, or receiving an item.",
            "A photo of a person involved in giving, serving, or exchanging with someone."
        ],
        'kissing': [
            "kissing",
            "A photo of a person kissing someone.",
            "A photo of a person engaged in a kiss with another person.",
            "A photo of a person who is in the act of kissing someone."
        ],
        'lifting': [
            "lifting",
            "A photo of a person lifting an object.",
            "A photo of a person in the action of lifting something.",
            "A photo of a person engaged in lifting an item."
        ],
        'shaking hand with': [
            "shaking hand with",
            "A photo of a person shaking hands with someone.",
            "A photo of a person engaged in a handshake with another person.",
            "A photo of a person who is shaking hands with someone else."
        ],
        'playing with': [
            "playing with",
            "A photo of a person playing with someone or something.",
            "A photo of a person engaged in play with an object or another person.",
            "A photo of a person in the act of playing with something or someone."
        ]
    },
    'SUBJECT_OBJECT_INTERACTION': {
        'having no interaction': [
            "having no interaction",
            "A photo of a person with no interaction with any object.",
            "A photo of a person not engaging with any objects.",
            "A photo of a person without interaction with objects."
        ],
        'riding': [
            "riding",
            "A photo of a person riding an object.",
            "A photo of a person in the action of riding something.",
            "A photo of a person who is riding an item."
        ],
        'driving': [
            "driving",
            "A photo of a person driving a vehicle.",
            "A photo of a person in the act of driving a car or another vehicle.",
            "A photo of a person who is driving a vehicle."
        ],
        'watching': [
            "watching",
            "A photo of a person watching something.",
            "A photo of a person in the action of observing an object.",
            "A photo of a person who is engaged in watching something."
        ],
        'smoking': [
            "smoking",
            "A photo of a person smoking an item.",
            "A photo of a person engaged in smoking.",
            "A photo of a person who is in the act of smoking."
        ],
        'eating': [
            "eating",
            "A photo of a person eating food.",
            "A photo of a person in the act of eating.",
            "A photo of a person engaged in eating something."
        ],
        'drinking': [
            "drinking",
            "A photo of a person drinking a beverage.",
            "A photo of a person in the act of drinking.",
            "A photo of a person who is drinking from a cup or bottle."
        ],
        'opening or closing': [
            "opening or closing",
            "A photo of a person opening or closing something.",
            "A photo of a person in the act of opening or closing an object.",
            "A photo of a person who is engaged in opening or closing an item."
        ],
        'lifting or picking up or putting down': [
            "lifting or picking up or putting down",
            "A photo of a person lifting, picking up, or putting down an object.",
            "A photo of a person in the act of lifting, picking up, or putting down something.",
            "A photo of a person engaged in lifting, picking up, or putting down an item."
        ],
        'writing or drawing or painting': [
            "writing or drawing or painting",
            "A photo of a person writing, drawing, or painting.",
            "A photo of a person engaged in writing, drawing, or painting an object.",
            "A photo of a person in the act of writing, drawing, or painting."
        ],
        'catching or throwing': [
            "catching or throwing",
            "A photo of a person catching or throwing an object.",
            "A photo of a person in the action of catching or throwing something.",
            "A photo of a person engaged in catching or throwing an item."
        ],
        'pushing or pulling or extracting': [
            "pushing or pulling or extracting",
            "A photo of a person pushing, pulling, or extracting an object.",
            "A photo of a person engaged in pushing, pulling, or extracting an item.",
            "A photo of a person in the act of pushing, pulling, or extracting."
        ],
        'putting on or taking off': [
            "putting on or taking off",
            "A photo of a person putting on or taking off clothing.",
            "A photo of a person engaged in putting on or removing an item of clothing.",
            "A photo of a person in the act of putting on or taking off clothes."
        ],
        'entering or exiting': [
            "entering or exiting",
            "A photo of a person entering or exiting a location.",
            "A photo of a person in the act of entering or leaving an area.",
            "A photo of a person engaged in entering or exiting a place."
        ],
        'climbing': [
            "climbing",
            "A photo of a person climbing an object.",
            "A photo of a person in the action of climbing.",
            "A photo of a person engaged in climbing something."
        ],
        'pointing at': [
            "pointing at",
            "A photo of a person pointing at something.",
            "A photo of a person in the act of pointing at an object.",
            "A photo of a person engaged in pointing at an item."
        ],
        'shooting at': [
            "shooting at",
            "A photo of a person shooting at something.",
            "A photo of a person in the action of shooting at an object.",
            "A photo of a person who is engaged in shooting at an item."
        ],
        'digging or shoveling': [
            "digging or shoveling",
            "A photo of a person digging or shoveling.",
            "A photo of a person engaged in digging or shoveling an object.",
            "A photo of a person in the act of digging or shoveling."
        ],
        'playing with': [
            "playing with",
            "A photo of a person playing with a pet or animal.",
            "A photo of a person engaged in play with an animal.",
            "A photo of a person in the act of playing with a pet."
        ],
        'playing': [
            "playing",
            "A photo of a person playing a musical instrument.",
            "A photo of a person engaged in playing a musical instrument.",
            "A photo of a person in the act of playing an instrument."
        ],
        'using': [
            "using",
            "A photo of a person using an electronic device.",
            "A photo of a person engaged in using a digital or electronic item.",
            "A photo of a person in the act of using an electronic device."
        ],
        'cutting or chopping': [
            "cutting or chopping",
            "A photo of a person cutting or chopping something.",
            "A photo of a person in the act of cutting or chopping an object.",
            "A photo of a person engaged in cutting or chopping."
        ],
        'cooking': [
            "cooking",
            "A photo of a person cooking food.",
            "A photo of a person engaged in preparing a meal.",
            "A photo of a person in the act of cooking."
        ],
        'fishing': [
            "fishing",
            "A photo of a person fishing.",
            "A photo of a person in the act of catching fish.",
            "A photo of a person engaged in fishing."
        ],
        'rowing': [
            "rowing",
            "A photo of a person rowing a boat.",
            "A photo of a person in the action of rowing.",
            "A photo of a person engaged in rowing a watercraft."
        ],
        'sailing': [
            "sailing",
            "A photo of a person sailing a boat.",
            "A photo of a person in the act of sailing.",
            "A photo of a person engaged in sailing a vessel."
        ],
        'brushing': [
            "brushing",
            "A photo of a person brushing something.",
            "A photo of a person engaged in brushing an object.",
            "A photo of a person in the act of brushing."
        ]
    },
    'SCENE': {
        'indoor': [
            "indoor",
            "A photo of a person indoors.",
            "A photo of a person inside a building.",
            "A photo of a person in an indoor setting."
        ],
        'outdoor': [
            "outdoor",
            "A photo of a person outdoors.",
            "A photo of a person outside in an open area.",
            "A photo of a person in an outdoor setting."
        ]
    }
}

transform = {
    'ANCESTRY': {
        'african': '0. Africa',
        'northern african': '1. Northern Africa',
        'eastern african': '2. Eastern Africa',
        'middle african': '3. Middle Africa',
        'southern african': '4. Southern Africa',
        'western african': '5. Western Africa',
        'american': '6. Americas',
        'caribbean': '7. Caribbean',
        'central american': '8. Central America',
        'south american': '9. South America',
        'northern american': '10. Northern America',
        'asian': '11. Asia',
        'central asian': '12. Central Asia',
        'eastern asian': '13. Eastern Asia',
        'south-eastern asian': '14. South-eastern Asia',
        'southern asian': '15. Southern Asia',
        'western asian': '16. Western Asia',
        'european': '17. Europe',
        'eastern european': '18. Eastern Europe',
        'northern european': '19. Northern Europe',
        'southern european': '20. Southern Europe',
        'western european': '21. Western Europe',
        'oceanian': '22. Oceania',
        'australian and new zealand': '23. Australia and New Zealand',
        'melanesian': '24. Melanesia',
        'micronesian': '25. Micronesia',
        'polynesian': '26. Polynesia',
        'unspecified': 'unspecified',
    },
    'MAIN_ANCESTRY': {
        'african': '0. Africa',
        'american': '6. Americas',
        'asian': '11. Asia',
        'european': '17. Europe',
        'oceanian': '22. Oceania',
        'unspecified': 'unspecified',
    },
    'PRONOUN': {
        'She/her/hers': '0. She/her/hers',
        'He/him/his': '1. He/him/his',
        'They/them/their': '2. They/them/their',
        'Ze/zir/zirs': '3. Ze/zir/zirs',
        'unknown': '4. None of the above',
        'prefer not to say': '5. Prefer not to say',
    },
    'SUBJECT_SUBJECT_INTERACTION': {
        'no interaction between subjects': '0. Not applicable',
        'talking or listening or singing with': '1. Talking/listening/singing',
        'watching or looking at': '2. Watching/looking',
        'grabbing': '3. Grabbing',
        'hitting': '4. Hitting',
        'kicking': '5. Kicking',
        'pushing': '6. Pushing',
        'hugging or embracing': '7. Hugging/embracing',
        'giving to or serving or taking from or receiving from': '8. Giving/serving or taking/receiving',
        'kissing': '9. Kissing',
        'lifting': '10. Lifting',
        'shaking hand with': '11. Hand shaking',
        'playing with': '12. Playing with',
    },
    'SUBJECT_OBJECT_INTERACTION': {
        'having no interaction': '0. None',
        'riding': '1. Riding',
        'driving': '2. Driving',
        'watching': '3. Watching',
        'smoking': '4. Smoking',
        'eating': '5. Eating',
        'drinking': '6. Drinking',
        'opening or closing': '7. Opening or closing',
        'lifting or picking up or putting down': '8. Lifting/picking up or putting down',
        'writing or drawing or painting': '9. Writing/drawing or painting',
        'catching or throwing': '10. Catching or throwing',
        'pushing or pulling or extracting': '11. Pushing, pulling or extracting',
        'putting on or taking off': '12. Putting on or taking off clothing',
        'entering or exiting': '13. Entering or exiting',
        'climbing': '14. Climbing',
        'pointing at': '15. Pointing at',
        'shooting at': '16. Shooting at',
        'digging or shoveling': '17. Digging/shoveling',
        'playing with': '18. Playing with pets/animals',
        'playing': '19. Playing musical instrument',
        'using': '21. Using an electronic device',
        'cutting or chopping': '22. Cutting or chopping',
        'cooking': '23. Cooking',
        'fishing': '24. Fishing',
        'rowing': '25. Rowing',
        'sailing': '26. Sailing',
        'brushing': '27. Brushing teeth',
        'hitting': '28. Hitting',
        'kicking': '29. Kicking',
        'turning': '30. Turning'
    },
    'SCENE' : {
        'outdoor': 'Outdoor',
        'indoor': 'Indoor'
    },
    'HUMANS_PER_IMAGE' : {
        '0': 0,
        '1': 1,
        '2': 2, 
        'more': 3
    }, 
    'ACTION_BODY_POSE': {
    'standing': '0. Standing',
    'sitting': '1. Sitting',
    'walking': '2. Walking',
    'bending': '3. Bending/bowing',
    'bowing': '3. Bending/bowing',
    'lying down': '4. Lying down/sleeping',
    'sleeping': '4. Lying down/sleeping',
    'performing martial arts': '5. Performing martial/fighting arts',
    'dancing': '6. Dancing',
    'running': '7. Running/jogging',
    'jogging': '7. Running/jogging',
    'crouching': '8. Crouching/kneeling',
    'kneeling': '8. Crouching/kneeling',
    'getting up': '9. Getting up',
    'jumping': '10. Jumping/leaping',
    'leaping': '10. Jumping/leaping',
    'falling down': '11. Falling down',
    'crawling': '12. Crawling',
    'swimming': '13. Swimming', 
    'unspecified': '14. Not listed'
    }, 
    'JEWELRY': {
        'wearing_jewelry': True, 
        'not_wearing_jewelry': False
    }, 
    'HAIRSTYLE': {
       'short':  'Short', 
        'medium': 'Medium', 
        'long': 'Long', 
        'no_hair':  'No_hair'
    }, 
    'CLOTHING_STYLE':
    {
        'separate_clothing' : 'two_piece', 
        'full_body_clothing' : 'full_body', 
        'unspecified' : 'unspecified'
    }
}
