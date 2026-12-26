import collections, re
STOP={
    'de':set('der die das und nicht werden wird den ein eine einem auch sind ist zu auf des im mit dem aus nach von sich für durch an als einer bei oder kann'.split()),
    'en':set('in the a to that it is for this with from are they by or at as has an their which and was have be of but on not you'.split()),
    'fr':set('le la les et dans un une qui que du des pour au son sa avec sur ces il pas est aussi aux sont cette ce plus ses ne se ou mais'.split()),
    'es':set('el la los las en es y de que del un una con se en no por su al para como más pero sus está entre también este fue ha lo o son'.split()),
    'pt':set('de que em e o a os as no na ao um uma do da dos das com se são por para como mais ou também está não foram sua seu nos nas pelo pela às é'.split())}

def lang(s):
    sample=s[:2400].lower()
    for k,pattern in [('zh',r'[\u4e00-\u9fff]'),('ar',r'[\u0600-\u06ff]'),('ru',r'[\u0400-\u04ff]')]:
        if len(re.findall(pattern,sample))>len(sample)*.10:return k
    tokens=collections.Counter(re.findall(r'[^\W\d_]+',sample))
    scores={k:sum(tokens[w] for w in ws) for k,ws in STOP.items()}
    return max(scores,key=scores.get) if max(scores.values())>2 else 'other'
