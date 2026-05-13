# data_prep.py
import random
import pandas as pd

skill_buckets = {
    'ml': ['machine learning', 'tensorflow', 'pytorch', 'scikit-learn', 'deep learning', 'neural networks'],
    'nlp': ['nlp', 'transformers', 'bert', 'spacy', 'nlp pipelines', 'sentiment analysis'],
    'cv': ['computer vision', 'opencv', 'yolov5', 'image processing', 'cnn', 'pytorch'],
    'web': ['javascript', 'react', 'node.js', 'django', 'flask', 'rest api']
}

jobs = [
    {'title': 'Machine Learning Engineer', 'skills': skill_buckets['ml'] + ['python', 'data structures']},
    {'title': 'NLP Engineer', 'skills': skill_buckets['nlp'] + ['python', 'nlp']},
    {'title': 'Computer Vision Engineer', 'skills': skill_buckets['cv'] + ['python']},
    {'title': 'Full Stack Developer', 'skills': skill_buckets['web'] + ['git']}
]

random.seed(42)

def make_resume(domains):
    name = 'Candidate ' + str(random.randint(100,999))
    skills = set(['python', 'git'])
    for d in domains:
        skills.update(skill_buckets[d])
    exp = 'Worked on ' + ', '.join(random.sample(list(skills), min(5, len(skills)))) + '.'
    edu = 'B.Tech in Computer Science'
    text = f"{name}\nEducation: {edu}\nExperience: {exp}\nSkills: {', '.join(sorted(skills))}"
    return text

rows = []
for i in range(400):
    job = random.choice(jobs)
    # 40% chance good fit
    if random.random() < 0.4:
        if 'Machine' in job['title']:
            domains = ['ml']
        elif 'NLP' in job['title']:
            domains = ['nlp']
        elif 'Vision' in job['title']:
            domains = ['cv']
        else:
            domains = ['web']
    else:
        # not a good fit: random different domain
        domains = random.sample([k for k in skill_buckets.keys()], 1)
    resume_text = make_resume(domains)
    # label = 1 if resume domain matches job domain
    job_domain = 'ml' if 'Machine' in job['title'] else ('nlp' if 'NLP' in job['title'] else ('cv' if 'Vision' in job['title'] else 'web'))
    label = 1 if job_domain in domains else 0
    rows.append({'job_title': job['title'],
                 'job_desc': 'We are hiring for ' + job['title'] + '. Required skills: ' + ', '.join(job['skills']),
                 'resume_text': resume_text,
                 'label': label})

df = pd.DataFrame(rows)
df.to_csv('synthetic_resumes.csv', index=False)
print('Saved synthetic_resumes.csv', df.shape)
