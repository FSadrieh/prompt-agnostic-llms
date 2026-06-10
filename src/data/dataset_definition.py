# Dictionary over the datasets per split.
# Each dataset has the dataset_id, the subset (or None), the hf_split so the split of the dataset on HuggingFace,
# and a boolean flag indicating whether to load the dataset with hf_datasets 3.6.0
# The "all" dataset has all available individual datasets.
# You can create new datasets with different combination by adding a new dict entry (all used datasets need to be in all!)
DATASETS = {
    "all": {
        "train": [
            # Paraphrase Identification
            ("glue", "mrpc", "train", False),
            ("glue", "qqp", "train", False),
            ("paws", "labeled_final", "train", False),
            # Closed-Book QA
            ("ai2_arc", "ARC-Challenge", "train", False),
            ("ai2_arc", "ARC-Easy", "train", False),
            ("kilt_tasks", "hotpotqa", "train", False),
            ("trivia_qa", "unfiltered", "train", False),
            ("web_questions", None, "train", False),
            ("wiki_qa", None, "train", False),
            # Extractive QA
            ("adversarial_qa", "dbidaf", "train", False),
            ("adversarial_qa", "dbert", "train", False),
            ("adversarial_qa", "droberta", "train", False),
            ("duorc", "SelfRC", "train", False),
            ("duorc", "ParaphraseRC", "train", False),
            ("ropes", None, "train", False),
            ("squad_v2", None, "train", False),
            ("super_glue", "record", "train", False),
            ("quoref", None, "train", True),
            ("Zaid/coqa_expanded", None, "train", True),  # Replacing tydiqa as it is multilingual
            # Multiple-Choice QA
            ("cos_e", "v1.11", "train", False),
            ("cosmos_qa", None, "train", True),
            ("dream", None, "train", True),
            ("openbookqa", "main", "train", False),
            ("qasc", None, "train", False),
            ("quail", None, "train", False),
            ("quarel", None, "train", False),
            ("quartz", None, "train", False),
            ("race", "high", "train", False),
            ("race", "middle", "train", False),
            ("sciq", None, "train", False),
            # ("social_i_qa", None, "train", True), Not enough templates
            ("super_glue", "boolq", "train", False),
            ("super_glue", "multirc", "train", False),
            # Replacing wikihop as it is not downloadable from huggingface anymore
            # ("riddle_sense", None, "train", True),  Not enough templates
            ("wiqa", None, "train", True),
            ("piqa", None, "train", True),
            # Sentiment
            ("amazon_polarity", None, "train", False),
            ("app_reviews", None, "train", False),
            ("imdb", None, "train", False),
            ("rotten_tomatoes", None, "train", False),
            ("yelp_review_full", None, "train", False),
            # Structure-to-Text
            ("common_gen", None, "train", False),
            # ("wiki_bio", None, "train", True), Not enough templates
            # Summarization
            ("cnn_dailymail", "3.0.0", "train", False),
            ("scitldr", "Abstract", "train", True),  # Replacing gigaword as it does not exist on huggingface anymore
            ("multi_news", None, "train", True),
            ("knkarthick/samsum", None, "train", False),
            ("xsum", None, "train", True),
            # Topic Classification
            ("ag_news", None, "train", False),
            ("dbpedia_14", None, "train", False),
            ("trec", None, "train", True),
        ],
        "validation": [
            # Paraphrase Identification
            ("glue", "mrpc", "validation", False),
            ("glue", "qqp", "validation", False),
            ("paws", "labeled_final", "validation", False),
            # Closed-Book QA
            ("ai2_arc", "ARC-Challenge", "validation", False),
            ("ai2_arc", "ARC-Easy", "validation", False),
            ("kilt_tasks", "hotpotqa", "validation", False),
            ("trivia_qa", "unfiltered", "validation", False),
            ("web_questions", None, "test", False),
            ("wiki_qa", None, "validation", False),
            # Extractive QA
            ("adversarial_qa", "dbidaf", "validation", False),
            ("adversarial_qa", "dbert", "validation", False),
            ("adversarial_qa", "droberta", "validation", False),
            ("duorc", "SelfRC", "validation", False),
            ("duorc", "ParaphraseRC", "validation", False),
            ("ropes", None, "validation", False),
            ("squad_v2", None, "validation", False),
            ("super_glue", "record", "validation", False),
            ("quoref", None, "validation", True),
            ("Zaid/coqa_expanded", None, "validation", True),
            # Multiple-Choice QA
            ("cos_e", "v1.11", "validation", False),
            ("cosmos_qa", None, "validation", True),
            ("dream", None, "validation", True),
            ("openbookqa", "main", "validation", False),
            ("qasc", None, "validation", False),
            ("quail", None, "validation", False),
            ("quarel", None, "validation", False),
            ("quartz", None, "validation", False),
            ("race", "high", "validation", False),
            ("race", "middle", "validation", False),
            ("sciq", None, "validation", False),
            # ("social_i_qa", None, "validation", True), Not enough templates
            ("super_glue", "boolq", "validation", False),
            ("super_glue", "multirc", "validation", False),
            # ("riddle_sense", None, "validation", True), Not enough templates
            ("wiqa", None, "validation", True),
            ("piqa", None, "validation", True),
            # Sentiment
            ("amazon_polarity", None, "test", False),
            # ("app_reviews", None, "validation", False), # Does not have a validation split
            ("imdb", None, "test", False),
            ("rotten_tomatoes", None, "validation", False),
            ("yelp_review_full", None, "test", False),
            # Structure-to-Text
            ("common_gen", None, "validation", False),
            # ("wiki_bio", None, "val", True), Not enough templates
            # Summarization
            ("cnn_dailymail", "3.0.0", "validation", False),
            ("scitldr", "Abstract", "validation", True),  # Replacing gigaword as it does not exist on huggingface anymore
            ("multi_news", None, "validation", True),
            ("knkarthick/samsum", None, "validation", False),
            ("xsum", None, "validation", True),
            # Topic Classification
            ("ag_news", None, "test", False),
            ("dbpedia_14", None, "test", False),
            ("trec", None, "test", True),
        ],
        "test": [
            # Coreference Resolution
            ("super_glue", "wsc.fixed", "validation", False),
            ("winogrande", "winogrande_xl", "test", False),
            # Natural Language Inference
            ("super_glue", "cb", "validation", False),
            ("super_glue", "rte", "validation", False),
            ("anli", None, "test_r1", False),
            ("anli", None, "test_r2", False),
            ("anli", None, "test_r3", False),
            # Sentence Completion
            ("super_glue", "copa", "validation", False),
            ("story_cloze", "2016", "test", False),
            ("hellaswag", None, "test", False),
            # Word Sense Disambiguation
            ("super_glue", "wic", "validation", False),
        ],
    },
    "old": {
        "train": [
            ("Zaid/coqa_expanded", None, "train", True),
            ("Zaid/quac_expanded", None, "train", True),
            ("ade_corpus_v2", "Ade_corpus_v2_classification", "train", False),
            ("ade_corpus_v2", "Ade_corpus_v2_drug_ade_relation", "train", False),
            ("ade_corpus_v2", "Ade_corpus_v2_drug_dosage_relation", "train", False),
            ("adversarial_qa", "adversarialQA", "train", False),
            ("adversarial_qa", "dbert", "train", False),
            ("adversarial_qa", "dbidaf", "train", False),
            ("adversarial_qa", "droberta", "train", False),
            ("aeslc", None, "train", False),
            ("ag_news", None, "train", False),
            ("ai2_arc", "ARC-Challenge", "train", False),
            ("ai2_arc", "ARC-Easy", "train", False),
            ("amazon_polarity", None, "train", False),
            ("aqua_rat", "raw", "train", False),
            ("art", None, "train", False),
            ("banking77", None, "train", False),
            ("billsum", None, "train", False),
            ("bing_coronavirus_query_set", None, "train", False),
            ("biosses", None, "train", False),
            ("blbooksgenre", "title_genre_classifiction", "train", True),
            ("cbt", "CN", "train", False),
            ("cbt", "NE", "train", False),
            ("cbt", "P", "train", False),
            ("cbt", "V", "train", False),
            ("cbt", "raw", "train", False),
            ("cnn_dailymail", "3.0.0", "train", False),
            ("codah", "codah", "train", False),
            ("codah", "fold_0", "train", False),
            ("codah", "fold_1", "train", False),
            ("codah", "fold_2", "train", False),
            ("codah", "fold_3", "train", False),
            ("codah", "fold_4", "train", False),
            ("common_gen", None, "train", False),
            ("commonsense_qa", None, "train", False),
            ("cos_e", "v1.0", "train", False),
            ("cos_e", "v1.11", "train", False),
            ("cosmos_qa", None, "train", True),
            ("dbpedia_14", None, "train", False),
            ("discovery", "discovery", "train", False),
            ("dream", None, "train", True),
            ("drop", None, "train", False),
            ("ecthr_cases", "alleged-violation-prediction", "train", True),
            ("emotion", None, "train", False),
            ("financial_phrasebank", "sentences_allagree", "train", True),
            ("freebase_qa", None, "train", True),
            ("generated_reviews_enth", None, "train", True),
            ("google_wellformed_query", None, "train", True),
            ("guardian_authorship", "cross_topic_1", "train", True),
            ("guardian_authorship", "cross_topic_7", "train", True),
            ("gutenberg_time", None, "train", False),
            ("hans", None, "train", True),
            ("health_fact", None, "train", True),
            ("hlgd", None, "train", True),
            ("hotpot_qa", "distractor", "train", False),
            ("hotpot_qa", "fullwiki", "train", False),
            ("humicroedit", "subtask-1", "train", True),
            ("humicroedit", "subtask-2", "train", True),
            ("hyperpartisan_news_detection", "byarticle", "train", True),
            ("hyperpartisan_news_detection", "bypublisher", "train", True),
            ("imdb", None, "train", False),
            ("kilt_tasks", "hotpotqa", "train", False),
            ("lama", "trex", "train", True),
            ("lambada", None, "train", False),
            ("limit", None, "train", True),
            ("math_dataset", "algebra__linear_1d", "train", True),
            ("math_dataset", "algebra__linear_1d_composed", "train", True),
            ("math_dataset", "algebra__linear_2d", "train", True),
            ("math_dataset", "algebra__linear_2d_composed", "train", True),
            ("math_qa", None, "train", True),
            ("medal", None, "train", True),
            ("medical_questions_pairs", None, "train", False),
            ("meta_woz", "dialogues", "train", True),
            ("mocha", None, "train", True),
            ("movie_rationales", None, "train", True),
            ("multi_nli", None, "train", False),
            ("mwsc", None, "train", True),
            ("ncbi_disease", None, "train", True),
            ("newspop", None, "train", True),
            ("nlu_evaluation_data", None, "train", True),
            ("numer_sense", None, "train", True),
            ("onestop_english", None, "train", False),
            ("openbookqa", "additional", "train", False),
            ("openbookqa", "main", "train", False),
            ("paws", "labeled_final", "train", False),
            ("paws", "labeled_swap", "train", False),
            ("paws", "unlabeled_final", "train", False),
            ("paws-x", "en", "train", False),
            ("piqa", None, "train", True),
            ("poem_sentiment", None, "train", False),
            ("pubmed_qa", "pqa_labeled", "train", False),
            ("qasc", None, "train", False),
            ("quail", None, "train", False),
            ("quarel", None, "train", False),
            ("quartz", None, "train", False),
            ("quora", None, "train", True),
            ("quoref", None, "train", True),
            ("race", "all", "train", False),
            ("race", "high", "train", False),
            ("race", "middle", "train", False),
            ("riddle_sense", None, "train", True),
            ("ropes", None, "train", False),
            ("rotten_tomatoes", None, "train", False),
            ("scan", "addprim_jump", "train", True),
            ("scan", "addprim_turn_left", "train", True),
            ("scan", "filler_num0", "train", True),
            ("scan", "filler_num1", "train", True),
            ("scan", "filler_num2", "train", True),
            ("scan", "filler_num3", "train", True),
            ("scan", "length", "train", True),
            ("scan", "simple", "train", True),
            ("scan", "template_around_right", "train", True),
            ("scan", "template_jump_around_right", "train", True),
            ("scan", "template_opposite_right", "train", True),
            ("scan", "template_right", "train", True),
            ("scicite", None, "train", True),
            ("sciq", None, "train", False),
            ("scitail", "tsv_format", "train", False),
            ("scitldr", "Abstract", "train", True),
            ("sem_eval_2010_task_8", None, "train", False),
            ("sent_comp", None, "train", True),
            ("sms_spam", None, "train", False),
            ("snips_built_in_intents", None, "train", False),
            ("snli", None, "train", False),
            ("social_i_qa", None, "train", True),
            ("species_800", None, "train", True),
            ("squad", None, "train", False),
            ("sst", "default", "train", True),
            ("stsb_multi_mt", "en", "train", False),
            ("subjqa", "books", "train", True),
            ("subjqa", "electronics", "train", True),
            ("subjqa", "grocery", "train", True),
            ("subjqa", "movies", "train", True),
            ("subjqa", "restaurants", "train", True),
            ("subjqa", "tripadvisor", "train", True),
            ("swag", "regular", "train", False),
            ("tab_fact", "tab_fact", "train", True),
            ("trec", None, "train", True),
            ("tweet_eval", "emoji", "train", False),
            ("tweet_eval", "emotion", "train", False),
            ("tweet_eval", "hate", "train", False),
            ("tweet_eval", "irony", "train", False),
            ("tweet_eval", "offensive", "train", False),
            ("tweet_eval", "sentiment", "train", False),
            ("tweet_eval", "stance_abortion", "train", False),
            ("tweet_eval", "stance_atheism", "train", False),
            ("tweet_eval", "stance_climate", "train", False),
            ("tweet_eval", "stance_feminist", "train", False),
            ("tweet_eval", "stance_hillary", "train", False),
            ("wiki_qa", None, "train", False),
            ("wiki_split", None, "train", True),
            ("wiqa", None, "train", True),
            ("xnli", "en", "train", False),
            ("xsum", None, "train", True),
            ("yahoo_answers_topics", None, "train", False),
            ("yelp_polarity", None, "train", False),
            ("yelp_review_full", None, "train", False),
            ("zest", None, "train", True),
        ],
        "overlapping_val": [
            ("Zaid/coqa_expanded", None, "validation", True),
            ("Zaid/quac_expanded", None, "validation", True),
            ("adversarial_qa", "adversarialQA", "validation", False),
            ("adversarial_qa", "dbert", "validation", False),
            ("adversarial_qa", "dbidaf", "validation", False),
            ("adversarial_qa", "droberta", "validation", False),
            ("aeslc", None, "validation", False),
            ("ag_news", None, "test", False),
            ("ai2_arc", "ARC-Challenge", "validation", False),
            ("ai2_arc", "ARC-Easy", "validation", False),
            ("amazon_polarity", None, "test", False),
            ("aqua_rat", "raw", "validation", False),
            ("art", None, "validation", False),
            ("asnq", None, "validation", False),
            ("banking77", None, "test", False),
            ("billsum", None, "test", False),
            ("cbt", "CN", "validation", False),
            ("cbt", "NE", "validation", False),
            ("cbt", "P", "validation", False),
            ("cbt", "V", "validation", False),
            ("cnn_dailymail", "3.0.0", "validation", False),
            ("common_gen", None, "validation", False),
            ("commonsense_qa", None, "validation", False),
            ("cos_e", "v1.0", "validation", False),
            ("cos_e", "v1.11", "validation", False),
            ("cosmos_qa", None, "validation", True),
            ("dbpedia_14", None, "test", False),
            ("discofuse", "discofuse-wikipedia", "validation", False),
            ("discovery", "discovery", "validation", False),
            ("dream", None, "validation", True),
            ("drop", None, "validation", False),
            ("ecthr_cases", "alleged-violation-prediction", "validation", True),
            ("emotion", None, "validation", False),
            ("freebase_qa", None, "validation", True),
            ("generated_reviews_enth", None, "validation", True),
            ("google_wellformed_query", None, "validation", True),
            ("guardian_authorship", "cross_genre_1", "validation", True),
            ("guardian_authorship", "cross_topic_4", "validation", True),
            ("guardian_authorship", "cross_topic_7", "validation", True),
            ("hans", None, "validation", True),
            ("hlgd", None, "validation", True),
            ("hotpot_qa", "distractor", "validation", False),
            ("hotpot_qa", "fullwiki", "validation", False),
            ("humicroedit", "subtask-1", "validation", True),
            ("humicroedit", "subtask-2", "validation", True),
            ("imdb", None, "test", False),
            ("kelm", None, "validation", True),
            ("kilt_tasks", "hotpotqa", "validation", False),
            ("lambada", None, "validation", False),
            ("limit", None, "test", True),
            ("math_dataset", "algebra__linear_1d", "test", True),
            ("math_dataset", "algebra__linear_1d_composed", "test", True),
            ("math_dataset", "algebra__linear_2d", "test", True),
            ("math_dataset", "algebra__linear_2d_composed", "test", True),
            ("math_qa", None, "validation", True),
            ("mc_taco", None, "test", True),
            ("medal", None, "validation", True),
            ("meta_woz", "dialogues", "test", True),
            ("mocha", None, "validation", True),
            ("movie_rationales", None, "validation", True),
            ("multi_nli", None, "validation_matched", False),
            ("mwsc", None, "validation", True),
            ("ncbi_disease", None, "validation", True),
            ("openbookqa", "additional", "validation", False),
            ("openbookqa", "main", "validation", False),
            ("paws-x", "en", "validation", False),
            ("piqa", None, "validation", True),
            ("poem_sentiment", None, "validation", False),
            ("qa_zre", None, "validation", False),
            ("qasc", None, "validation", False),
            ("quail", None, "validation", False),
            ("quarel", None, "validation", False),
            ("quartz", None, "validation", False),
            ("quoref", None, "validation", True),
            ("race", "all", "validation", False),
            ("race", "high", "validation", False),
            ("race", "middle", "validation", False),
            ("riddle_sense", None, "validation", True),
            ("ropes", None, "validation", False),
            ("rotten_tomatoes", None, "validation", False),
            ("scan", "addprim_jump", "test", True),
            ("scan", "addprim_turn_left", "test", True),
            ("scan", "filler_num0", "test", True),
            ("scan", "filler_num1", "test", True),
            ("scan", "filler_num2", "test", True),
            ("scan", "filler_num3", "test", True),
            ("scan", "length", "test", True),
            ("scan", "simple", "test", True),
            ("scan", "template_around_right", "test", True),
            ("scan", "template_jump_around_right", "test", True),
            ("scan", "template_opposite_right", "test", True),
            ("scan", "template_right", "test", True),
            ("scicite", None, "validation", True),
            ("sciq", None, "validation", False),
            ("scitail", "tsv_format", "validation", False),
            ("sem_eval_2010_task_8", None, "test", False),
            ("sent_comp", None, "validation", True),
            ("sick", None, "validation", True),
            ("snli", None, "validation", False),
            ("social_i_qa", None, "validation", True),
            ("species_800", None, "validation", True),
            ("squad", None, "validation", False),
            ("sst", "default", "validation", True),
            ("stsb_multi_mt", "en", "dev", False),
            ("swag", "regular", "validation", False),
            ("tab_fact", "tab_fact", "validation", True),
            ("trec", None, "test", True),
            ("tweet_eval", "emoji", "validation", False),
            ("tweet_eval", "emotion", "validation", False),
            ("tweet_eval", "hate", "validation", False),
            ("tweet_eval", "irony", "validation", False),
            ("tweet_eval", "offensive", "validation", False),
            ("tweet_eval", "sentiment", "validation", False),
            ("tweet_eval", "stance_abortion", "validation", False),
            ("tweet_eval", "stance_feminist", "validation", False),
            ("tweet_eval", "stance_hillary", "validation", False),
            ("wiki_qa", None, "validation", False),
            ("wiki_split", None, "validation", True),
            ("wino_bias", "type1_anti", "test", False),
            ("wino_bias", "type1_pro", "test", False),
            ("wino_bias", "type2_anti", "test", False),
            ("wino_bias", "type2_pro", "test", False),
            ("wiqa", None, "validation", True),
            ("xnli", "en", "validation", False),
            ("xsum", None, "validation", True),
            ("yelp_polarity", None, "test", False),
            ("yelp_review_full", None, "test", False),
            ("zest", None, "validation", True),
        ],
        "validation": [
            ("craffel/openai_lambada", None, "test", True),
            ("crows_pairs", None, "test", True),
            ("esnli", None, "validation", True),
            ("fever", "v1.0", "paper_dev", True),
            ("glue", "ax", "test", False),
            ("glue", "cola", "test", False),
            ("glue", "mnli_matched", "test", False),
            ("glue", "mnli_mismatched", "test", False),
            ("glue", "mrpc", "test", False),
            ("glue", "qnli", "test", False),
            ("glue", "qqp", "test", False),
            ("glue", "rte", "test", False),
            ("glue", "sst2", "test", False),
            ("glue", "stsb", "test", False),
            ("glue", "wnli", "test", False),
            ("squad_adversarial", "AddSent", "validation", True),
            ("squad_v2", None, "validation", False),
            ("super_glue", "axb", "test", False),
            ("super_glue", "axg", "test", False),
            ("wiki_bio", None, "val", True),
            ("xquad", "xquad.en", "validation", False),
            ("xquad_r", "en", "validation", False),
        ],
        "test": [
            ("anli", None, "test_r1", False),
            ("anli", None, "test_r2", False),
            ("anli", None, "test_r3", False),
            ("hellaswag", None, "test", False),
            ("story_cloze", "2016", "test", False),
            ("winograd_wsc", "wsc273", "test", True),
            ("winograd_wsc", "wsc285", "test", True),
            ("winogrande", "winogrande_debiased", "test", False),
            ("winogrande", "winogrande_l", "test", False),
            ("winogrande", "winogrande_m", "test", False),
            ("winogrande", "winogrande_s", "test", False),
            ("winogrande", "winogrande_xl", "test", False),
            ("winogrande", "winogrande_xs", "test", False),
        ],
    },
    "paws": {
        "train": [
            ("paws", "labeled_final", "train", False),
            ("paws", "labeled_swap", "train", False),
            ("paws", "unlabeled_final", "train", False),
            ("paws-x", "en", "train", False),
        ],
        "validation": [
            ("paws-x", "en", "validation", False),
        ],
        "test": [
            (
                "paws-x",
                "en",
                "validation",
                False,
            ),  # We dont have a real test split here
        ],
    },
}

# Template UUIDs to remove, keyed by (hf_dataset_id, subset).
# VAL_REMOVED_TEMPLATES applies to both train and validation splits; TEST_REMOVED_TEMPLATES applies to test.
VAL_REMOVED_TEMPLATES = {
    ("adversarial_qa", "dbert"): {"00755780-f3c0-44b4-b159-8f3873cdb16a"},  # Question Creation
    ("adversarial_qa", "dbidaf"): {"c7a80603-d610-4999-98a7-815b2f84592d"},  # Question Generation
    ("adversarial_qa", "droberta"): {"00755780-f3c0-44b4-b159-8f3873cdb163"},  # Question generation
    ("ai2_arc", "ARC-Challenge"): {"32f7eb4d-dd38-4503-b67d-a8a96ab40449"},  # Picking all incorrect options
    ("ai2_arc", "ARC-Easy"): {"c988ee30-a523-457b-af21-87353349b543"},  # MC QA but pick wrong labels
    ("cnn_dailymail", "3.0.0"): {
        "b4ff2f63-8539-4d9c-9858-42fa5f95ba56",  # Generate story from summary
        "efa42de6-7a20-4e35-92fc-919a5eb0b77e",  # Generate story from summary
    },
    ("common_gen", None): {
        "b7012213-04c4-424d-85fb-39d63d8a0ca2",  # Fact extraction
        "ed215962-8e51-45e7-b025-6e822f877098",  # Fact extraction
    },
    ("cos_e", "v1.11"): {
        "55dd7471-c01e-4197-a8cd-d8e6359ef582",  # Answer reasoning
        "73f0f76b-c7f9-41fd-b4df-705625ab8241",  # Answer reasoning
        "90a7d84f-0316-4b28-a4fe-2f61c0126158",  # Answer reasoning
        "a8036e94-ad4a-4f26-9765-cf7223800138",  # Answer reasoning
        "e57a5c48-209c-4e82-b061-dbc8d124dffa",  # Answer reasoning
    },
    ("cosmos_qa", None): {
        "015f333d-2a15-4552-9fe3-a20bd781001e",  # Question generation
        "67d6ba13-4958-4e5e-842c-ada92aead6cc",  # Free QA
        "7c30b1a1-14da-4458-95e8-c35f8de23110",  # Free form QA
        "c07c459e-f1f7-409e-9da7-fe5c993a4933",  # Free form QA
        "e640e365-091c-491e-a87e-f529514607e5",  # Free generation QA
    },
    ("dream", None): {"5c53fe97-b8b9-4c91-bd75-b3f8e056bd01"},  # Story generation
    ("duorc", "ParaphraseRC"): {
        "09adcadd-fa7b-4154-91cb-fe822bf8e00e",  # Context generation
        "842e346b-2d26-43a2-9a3a-9154f04eb76a",  # Question Generation
        "a8597645-cfed-4f54-ba0d-c23eaafaa131",  # Title generation
        "ce3649d8-fd90-4a77-8819-4eb20b1c83a9",  # Question generation
    },
    ("duorc", "SelfRC"): {
        "1f544641-ba15-44ef-bfcd-c951d320eb9a",  # Question generation
        "af62f222-a8d2-439f-9586-52e0279d25cc",  # Question generation
        "c76b38f1-b47a-4354-960d-58d2f0974d14",  # Context generation
        "d486ac96-de6b-403a-8628-5adb23252194",  # Title generation
    },
    ("glue", "mrpc"): {"3b88d2c4-0aeb-4c6d-9ccc-653a388250a5"},  # Sentence generation
    ("knkarthick/samsum", None): {"9f571a72-6813-4307-9aae-753ca0f737c5"},  # Generation
    ("multi_news", None): {"bc910e51-c0a9-473c-aa85-adcab21b9ba9"},  # Generation
    ("paws", "labeled_final"): {"d9911dad-75fe-4506-9843-3a46ba5e49be"},  # Unclear
    ("piqa", None): {
        "5f4b4645-9438-4375-9062-083130e6d04e",  # Solution correction
        "99565244-4eaf-4004-a28b-4362ba5bcac3",  # Phrase completion
        "b5c69473-eedb-4c4f-a5fa-d4e266e43535",  # Label correction
        "c8c45ef1-2ffc-43d7-8710-b98c2fc4f699",  # Sentence completion
        "f42cd457-a14b-465a-a139-d7d2407a3bac",  # Label correction
    },
    ("qasc", None): {
        "3e1e6ca0-b95e-4e68-bb6a-cd47c8429658",  # NLI
        "c251edaf-a063-40fe-bd49-038843fcdb23",  # NLI
    },
    ("quail", None): {
        "773d1dad-ccc7-4f5d-936b-c43b2d3eedf7",  # Free form QA
        "7b0ce9fa-6aa0-4210-ab6c-1edd4b2f43df",  # Reasoning QA
    },
    ("quoref", None): {"bf525757-8cde-4839-81fb-a85be3fd1192"},  # Title generation
    ("race", "high"): {
        "46b64805-d02c-4aa3-a7c5-34503f3ad56d",  # Unsolvable
        "691f84af-ca02-458d-8912-f661aefccd52",  # Question generation
        "e1b9d073-e18e-4940-9868-5b4a35617c35",  # Free form QA
    },
    ("race", "middle"): {
        "1a68b62e-404c-4037-baec-7e20cb4c3f6b",  # Free form QA
        "9aedaa07-b815-4a35-890b-6100f00706aa",  # Question generation
        "af4869c4-35af-4644-86d9-27843ca4efd5",  # Unsolvable
    },
    ("riddle_sense", None): {
        "3df2405b-4a0e-4fcf-8600-b7f4843b945a",  # Unsolvable
        "ac002734-5b1f-4478-9ffc-f16d9ca2f70e",  # Free form QA
    },
    ("scitldr", "Abstract"): {"08b9e913-a305-46e2-aa43-f1126d76cf55"},  # Text generation
    ("social_i_qa", None): {
        "605691e9-df59-415d-a622-530734c7df38",  # Not solvable
        "b980667e-b4ca-44ce-aba9-5b47d3ccf406",  # Question generation
        "cbad777f-5794-4d71-bf3d-54da6043e5f1",  # Unsolvable
    },
    ("squad_v2", None): {
        "189dcc58-fd13-4771-ad03-7879a61c7ab7",  # Question Generation
        "20064b80-e4d0-41b7-9135-92c0077d5044",  # Topic Classification
        "338cc143-361e-4796-b035-31fb2201c49f",  # Topic Classification
        "7a44cd99-7420-4456-aaaa-34e2c81d1679",  # Question Generation
        "d768c181-1c9b-40c3-aa01-fc78c3b29875",  # Closed Book QA
        "e2e41877-4794-4ff9-9f92-a2a85105e2a7",  # Answerability classification
        "e51c23b9-5b10-4db3-a0d1-ba546830173d",  # Topic Classification
        "fdcf132e-6c70-4188-999e-93601ee8e089",  # Topic Classification
    },
    ("super_glue", "boolq"): {
        "492f0f88-4370-46cd-839b-1de37a55aeda",  # QA
        "6cb6a026-c070-470a-b75d-bb8fdf424e35",  # QA
        "7d21d974-0624-4d4f-9e8c-644e2d009cb5",  # QA
        "9a1bf459-8047-437c-9def-f21e960429cc",  # QA
        "b2b3cb60-d6e3-491c-a09a-8201e13e417e",  # QA
    },
    ("super_glue", "record"): {
        "147656b2-2dad-4028-96c4-f19d57cd1344",  # Extractive QA
        "24c267d4-359e-40a9-83d2-bff904d63b09",  # Sentence generation
        "441c70e3-095a-44a1-8163-bc3b666b7ea1",  # MC QA
        "64013fb3-1afd-4e5a-8777-b164ca3b8e18",  # Extractive QA
        "90fc9ecb-c706-4c03-bb7e-4fe9fcd777f6",  # Extractive QA
        "94577b75-2eac-4eae-b367-3b413c4188c6",  # Next sentence generation
        "9579b54e-4f0f-4e43-8907-af57112cc857",  # MC QA
        "9b688cf3-28bf-4f33-94cf-e73e4fa8c608",  # MC QA
        "a99a92e0-e1ee-4ec3-a38a-3be4303ba017",  # Subject Generation
        "de5b635e-c2f4-40bb-81ac-650f1b45564b",  # MC QA
        "df8d0822-2cad-42de-8191-687ae47f6098",  # Extractive QA
        "dfa3052f-ede8-42c2-b99a-bc5762c4fdc6",  # Extractive QA
        "f7a92707-c531-42cb-81b4-063976e013cb",  # Extractive QA
    },
    ("trec", None): {
        "71090d59-dd02-4cbd-8032-ad86179b9bd4",  # Not solvable
        "cfa8fde0-8320-4050-8d6e-7619ab14adea",  # Not solvable
    },
    ("trivia_qa", "unfiltered"): {"5946db1a-a068-4a31-a06f-74a7d976cb6d"},  # Question generation
    ("wiki_bio", None): {
        "53694802-680c-4584-8b07-686f56c45278",  # Text-to-Structure
        "788c1adf-bc8e-40ed-a81f-ac6f0dfcb471",  # Text-to-Structure
        "a954e5bb-c763-4d8e-82a8-7e96cfce8b78",  # Guess person
        "d14f4527-cd06-484b-af25-ba9082bcda38",  # Text-to-Structure
    },
    ("wiqa", None): {
        "5dfee2c2-9742-4003-8ab6-dfe0ce5a745b",  # Not solvable
        "667c291f-6a36-4334-aa49-804c9e72500b",  # Not correct English
        "6cf2b300-6790-4120-9592-9db63bec221b",  # Not correct English
        "a17313bd-94bb-47ab-82bf-538df1b1ad5f",  # Not correct English
    },
}

TEST_REMOVED_TEMPLATES = {
    ("super_glue", "copa"): {"744047dc-1298-45a2-8d68-d67e3f834ded"},
    ("super_glue", "rte"): {"8fb1c6aa-20e9-438c-bece-c6af1c746449"},
    ("super_glue", "wic"): {"f934a96d-fe4d-4075-aa47-5595b9a604c7"},
    ("hellaswag", None): {
        "196a016d-bd25-4387-90b9-53197fd43b1e",  # Topic Classification
        "1fd44f45-d0e6-41ad-a01f-737f4c53645b",  # Sentence completion
        "4ebf22a1-2d23-426c-a083-b43fc8567687",  # Topic Classification
        "663470b8-3fab-449c-84ab-6c4738da51b3",  # Appropriate continuation
        "a8ab00ee-78ad-465b-bbf0-9cd3d242dd7e",  # Free form previous sentence generation
        "d95b81c4-5db7-44c1-926e-c7222c896a32",  # Appropriate continuation
    },
    ("story_cloze", "2016"): {"baffa716-43cf-4954-a35c-655d775321e6"},  # Free form generation
}
