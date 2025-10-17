import os
import glob
import re
import numpy as np

rep_map = {
    "：": ",",
    "；": ",",
    "，": ",",
    "。": ".",
    "！": "!",
    "？": "?",
    "\n": ".",
    "·": ",",
    "、": ",",
    "...": "…",
    "...": "…",
    "……": "…",
    "$": ".",
    "“": "'",
    "”": "'",
    '"': "'",
    "‘": "'",
    "’": "'",
    "（": "'",
    "）": "'",
    "(": "'",
    ")": "'",
    "《": "'",
    "》": "'",
    "【": "'",
    "】": "'",
    "[": "'",
    "]": "'",
    "—": "-",
    "～": "-",
    "~": "-",
    "「": "'",
    "」": "'",
}
clean_pattern = re.compile("|".join(re.escape(p) for p in rep_map.keys()))
punctuation = ["!", "?", "…", ",", ".", "'", "-"]


def is_chinese(string):
    """
    检查整个字符串是否包含中文
    :param string: 需要检查的字符串
    :return: bool
    """
    for ch in string:
        if u'\u4e00' <= ch <= u'\u9fff':
            return True
    return False

def split_words(txt_clean):
    p1 = re.compile(r'[A-Za-z\' ]+')
    engs = re.findall(p1, txt_clean)
    hanzi = re.split(p1, txt_clean)
    assert len(hanzi) > len(engs) and len(hanzi) - len(engs) <= 1

    if len(hanzi) > len(engs):
        engs.append('')
    assert len(hanzi) == len(engs)

    words = []
    for h, e in zip(hanzi, engs):
        if h:
            words.extend(list(h.strip()))
        if e:
            words.extend(e.strip().split())

    return words


def parse_split_words(text, label):
    '''
    egs:
        input:
            text: 我就#1喜欢#1你们#1这股#1down to earth#3又#1hardworking的#1劲儿#4。
            label: wo3 jiu4 xi3 huan1 ni3 men5 zhe4 gu3 / D AW1 N / T UW1 / ER1 TH / you4 / HH AA2 R D . W UW1 . K IH0 NG / de5 jinr4
        output:
            words: [['我'], ['就', '#1'], ['喜'], ['欢', '#1'], ['你'], ['们', '#1'], ['这'], ['股', '#1'], ['down'], ['to'], ['earth'], ['#3'], ['又', '#1'], ['hardworking'], ['的', '#1'], ['劲儿'], ['#4']]
            pinyin_label: [['wo3'], ['jiu4', '#1'], ['xi3'], ['huan1', '#1'], ['ni3'], ['men5', '#1'], ['zhe4'], ['gu3', '#1'], ['D AW1 N'], ['T UW1'], ['ER1 TH'], ['#3'], ['you4', '#1'], ['HH AA2 R D . W UW1 . K IH0 NG'], ['de5', '#1'], ['jinr4'], ['#4']]
    '''

    # 处理成以 #4 结尾
    # text = re.sub(r'( ，)+', '，', text.replace('”，', '，').replace('》，', '，').replace('」，', '，'))
    # text = text.replace('，', '#3')
    # text = re.sub(r'(#3)+', '#3', text)
    # text = text.replace('#3#4', '#4').replace('#2#3', '#2')

    text = text.replace('#2#1', '#2')
    text = re.sub(r"#4.+", "#4", text)

    text = text.replace('，', '#3，')
    text = text.replace('#3，', '#5').replace('#3。', '#5')
    text = text.replace('#1', ' ').replace('#2', ' ').replace('#3', ' ')
    text = text.replace('#5', '#3')
    text = re.sub(r'(#3)+', '#3', text)
    text = text.replace('#3#4', '#4').replace('#2#3', '#2').replace('#3 #3', '#3')

    assert text[-2:] == "#4"
    # print('---', text)

    # 去除文本中的标点
    text = text.replace('‘', ' ').replace('；', ' ').replace('《', ' ').replace('》', ' ').replace('「', ' ').replace('」', ' ').replace(';', ' ').replace('\"', ' ').replace('，', ' ').replace('：', ' ').replace('！', ' ').replace(',', ' ').replace('？', ' ').replace('“', ' ').replace('”', ' ').replace('—', ' ').replace('…', ' ').replace('(', ' ').replace(')', ' ').replace('（', ' ').replace('）', ' ').replace('。', ' ').replace('、', ' ')

    # pinyin列表中每一个元素代表：一个汉字或者一个单词的发音标注，如['wo3', 'jiu4', ..., 'D AW1 N', 'T UW1', 'ER1 TH', 'you4', ...]
    label_secs = [ seg.strip() for seg in label.split('/')]
    pinyin = []
    for seg in label_secs:
        if re.search(r'[A-Z]', seg):
            pinyin.append(seg)
        else:
            pinyin.extend(seg.split())

    # 处理儿化音汉字数与拼音标注数不匹配的问题，如：劲儿(jinr4)，二对一
    # jinr4  -> jin4 er5
    pinyin_new = []
    pattern_ = re.compile(r'([a-z]{2,6})(r)(\d)($)')
    for seg in pinyin:
        # if re.findall(pattern_, seg):
        if re.match(pattern_, seg):
            seg = re.sub(pattern_, r'\1\3 er5\3', seg)
            pinyin_new.extend(seg.split())
        else:
            pinyin_new.append(seg)
    pinyin = pinyin_new

    # 提取韵律信息
    rule = re.compile(r'#\d')
    prosody = re.findall(rule, text)   # ['#1', '#1', '#1', '#1', '#3', '#1', '#1', '#4']
    text_secs = [i.strip() for i in re.split('#\d', text) if i]    # ['我就', '喜欢', '你们', '这股', 'down to earth', '又', 'hardworking的', '劲儿']
    assert len(prosody) == len(text_secs)


    # 将每一个text块拆分成以汉字或者单词为单位
    # egs: words -> [['我', '就'], ['喜', '欢'], ['你', '们'], ['这', '股'], ['down', 'to', 'earth'], ['又'], ['hardworking', '的'], ['劲', '儿']]
    word_secs = []
    word_sec_num = [0]
    word_num = 0
    for seg in text_secs:
        part_words = []
        if is_chinese(seg) and re.search(r'[A-Za-z]', seg):   # 同时包含中英文
            part_words = split_words(seg)
        elif re.match(r'[A-Za-z ]', seg):    # 仅包含英文
            part_words = seg.strip().split()
        else:  # 仅包含中文
            part_words = list(seg.strip())
        part_words = [e for e in part_words if e and e != ' ']
        if part_words:
            word_secs.append([[e] for e in part_words])
            word_sec_num.append(len(part_words))
            word_num += len(part_words)
    assert len(prosody) == len(word_secs)
    assert len(pinyin) == word_num

    # 得出与 text_secs 对应的 pinyin_secs
    word_node = np.cumsum(word_sec_num)
    pinyin_secs = []
    pinyin_num = 0
    for i in range(len(word_node)-1):
        tmp = pinyin[word_node[i]:word_node[i+1]]
        if tmp:
            pinyin_secs.append([[e] for e in tmp])
            pinyin_num += len(tmp)
    assert len(prosody) == len(pinyin_secs)
    assert pinyin_num == word_num

    # print(word_secs)
    # print(pinyin_secs)
    # 在 word_secs 和 pinyin_secs 中穿插韵律信息
    for i in range(len(prosody)-1, -1, -1):
        p = prosody[i]
        if p in ['#1', '#2']:
            word_secs[i][-1].append(p)
            pinyin_secs[i][-1].append(p)
        else:
            word_secs.insert(i+1, [[p]])
            pinyin_secs.insert(i+1, [[p]])
    # print(word_secs)
    # print(pinyin_secs)
    words = [item for sublist in word_secs for item in sublist]
    pinyin_label = [item for sublist in pinyin_secs for item in sublist]
    assert len(words) == len(pinyin_label)

    return words, pinyin_label


def parse_zhen_phoneme(text, phone):
    zhPattern = re.compile(u'[\u4e00-\u9fa5]+')
    clean_text = clean_pattern.sub(lambda x: rep_map[x.group()], text)
    match = zhPattern.search(clean_text)
    is_en = False
    if '#' not in text.replace('#4', '') and not match:
        is_en = True
        text = text.replace('#4', '')
        text = text.replace('，', ' ， ')
        text = text.replace('- ', ' ').replace('%', ' ').replace('/', ' ') # replace('/ ', ' ')
        text = re.sub(r'\s+', ' ', text)

        # text = clean_pattern.sub(lambda x: rep_map[x.group()], text)
        # text = re.sub(r'( ,)+', ' ,', text)
        return text

    words, pinyin_label = parse_split_words(text, phone)

    for idx in range(len(words)):
        if re.search(r'[A-Z]', pinyin_label[idx][0]):
            pinyin_label[idx][0] = words[idx][0]

    if (not re.search(r'[A-Za-z\d]', text[-1])) and pinyin_label[-1][0] == '#4':
        pinyin_label[-1][0] = text[-1]

    if pinyin_label[-1][0] == '#4':
        pinyin_label[-1][0] = ','
    pinyin = ' '.join([tmp[0] for tmp in pinyin_label])
    pinyin = pinyin.replace('#3', ',')

    if 1:
            pattern = r"(qun)(\d)"
            repl = r"qvn\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(quan)(\d)"
            repl = r"qvan\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(que)(\d)"
            repl = r"qve\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(qu)(\d)"
            repl = r"qv\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(ju)(\d)"
            repl = r"jv\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(jue)(\d)"
            repl = r"jve\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(xun)(\d)"
            repl = r"xvn\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(xue)(\d)"
            repl = r"xve\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(xu)(\d)"
            repl = r"xv\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(juan)(\d)"
            repl = r"jvan\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(jun)(\d)"
            repl = r"jvn\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)

            pattern = r"(xuan)(\d)"
            repl = r"xvan\g<2>"
            pinyin = re.sub(pattern, repl, pinyin)


    return pinyin


def get_meta(text_path):
    cs = text_path.split('/')
    spk = cs[-4]
    kind = cs[-3]
    lang = cs[-2]
    utts = []
    with open(text_path) as f:
        texts = f.readlines()
        for idx in range(0, len(texts), 2):
            name = texts[idx].split('\t')[0].replace('\ufeff', '')
            text = texts[idx].split('\t')[1].strip()
            phoneme_ = texts[idx+1].strip()

            text = text.replace('&B', '')
            phoneme_ = phoneme_.replace('6', '2').replace('ve', 'ue').replace('vn','un').replace('van', 'uan')
            # print(name)

            pinyin = parse_zhen_phoneme(text, phoneme_)
            pinyin = clean_pattern.sub(lambda x: rep_map[x.group()], pinyin)
            pinyin = pinyin.lower()
            pinyin = re.sub(r'( ,)+', ' ,', pinyin)

            utt = '{}_{}_{}_{}|data/{}/{}/{}/wav/{}.wav|{}|{}|{}|{}'.format(spk, kind, lang, name,
                    spk, kind, lang, name,
                    spk,
                    lang,
                    text,
                    pinyin.replace('er55', 'er5').replace('er50', 'er5').replace('er51', 'er5').replace('er52', 'er5').replace('er53', 'er5').replace('er54', 'er5'))
            utts.append(utt)
    return utts



if 1:
    spks = glob.glob('data/*')
    res = []
    g = open('data/train.meta', 'w')

    for spk in spks:
        spk = spk.strip().split('/')[-1]
        text_paths = glob.glob('data/{}/speak/*/text.txt'.format(spk))

        for text_path in text_paths:
            utts = get_meta(text_path)
            res.extend(utts)

    for utt in res:
        g.write(utt + '\n')

