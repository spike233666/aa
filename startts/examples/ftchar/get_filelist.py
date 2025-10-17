import os
import glob
import re
import numpy as np
from startts.gpt.voice_tokenizer import VoiceBpeTokenizer
from startts.examples.ttssb.dataset import label_1, label_2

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


class SponBehavior():
    def __init__(self, text_path=None):
        self.text_path = text_path

        self.rep_map = {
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
            "<" : "<",
            ">" : ">",
            ":": ",",
            ";": ",",
        }
        self.clean_pattern = re.compile("|".join(re.escape(p) for p in self.rep_map.keys()))
        self.punctuation = ["!", "?", "…", ",", ".", "'", "-"]
        
        # self.label_1 = ['TEXT', 'STUR', 'REP', 'PAU', 'PROL', 'REAL', 'DOUT', 'SUR', 'COQU', 'LAGH', 'SNOR', 'CRY']
        # self.label_2 = ['SIGH', 'TSK', 'OTH', 'LAGHCACH', 'LAGHAWK', 'LAGHSCOF', 'LAGHINVL']

        self.label2num =  {
            "SIGH": 3000,
            "TSK": 3001,
            "OTH": 3002,
            "LAGHCACH": 3003,
            "LAGHAWK": 3004,
            "LAGHSCOF": 3005,
            "LAGHINVL": 3006    
        }

        self.tokenizer = VoiceBpeTokenizer('vocab.json')
    
    def process_text(self, text):
        text = text.replace('#4', '.').replace('#1', ' ').replace('#2', ' ').replace('#3', ' ').replace('%', ' ').replace('/', ' ').replace('——', ',')
        text = self.clean_pattern.sub(lambda x: self.rep_map[x.group()], text)
        text = text.replace('<LAGH,CACH>', '<LAGHCACH>').replace('<LAGH,AWK>', '<LAGHAWK>').replace('<LAGH,SCOF>', '<LAGHSCOF>').replace('<LAGH,INVL>', '<LAGHINVL>')
        text = text.replace('<LAGH, CACH>', '<LAGHCACH>').replace('<LAGH, AWK>', '<LAGHAWK>').replace('<LAGH, SCOF>', '<LAGHSCOF>').replace('<LAGH, INVL>', '<LAGHINVL>')
#         print('****: ', text)
        text = '<START>' + text + '<END>'

        tag_pattern = r'</?[^>]*?>'
        new_text = ""
        for s, tag in zip(re.split(tag_pattern, text)[1:], re.findall(tag_pattern, text)):
            if s.strip() == "":
                new_text += tag
            else:
                new_text += tag + "<" + s.strip() + ",TEXT>"
        new_text = new_text.replace('<START>', '').replace('<END>','')

        sub_texts = []
        for s, tag in zip(re.split(tag_pattern, new_text)[1:], re.findall(tag_pattern, new_text)):
            sub_texts.append(tag)
        return sub_texts

    def pinyin_match(self, pinyin):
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


    def get_meta(self):
        cs = self.text_path.split('/')
        spk = cs[-4]
        kind = cs[-3]
        lang = cs[-2]
        utts = []
        tokens = []
        with open(text_path) as f:
            texts = f.readlines()
            for idx in range(0, len(texts), 2):
                name = texts[idx].split('\t')[0].replace('\ufeff', '')
                text = texts[idx].split('\t')[1].strip()
                text = self.clean_pattern.sub(lambda x: self.rep_map[x.group()], text)

                pattern = r"([!?…,.'-])([,.])"
                repl = r"\g<1>"
                text = re.sub(pattern, repl, text.replace('#4', '.').replace('#1', ' ').replace('#2', ' ').replace('#3', ' '))

                print('****: ', name, text)
                phoneme_ = texts[idx+1].strip()
                phoneme_ = phoneme_.replace('<LAGH,CACH>', '<LAGHCACH>').replace('<LAGH,AWK>', '<LAGHAWK>').replace('<LAGH,SCOF>', '<LAGHSCOF>').replace('<LAGH,INVL>', '<LAGHINVL>')
                phoneme_ = phoneme_.replace('<LAGH, CACH>', '<LAGHCACH>').replace('<LAGH, AWK>', '<LAGHAWK>').replace('<LAGH, SCOF>', '<LAGHSCOF>').replace('<LAGH, INVL>', '<LAGHINVL>')
                phoneme_ = phoneme_.replace('6', '2')

                # 儿化音匹配模板
                if re.search(r'([a-z]{2,6})(r)(\d)', phoneme_):
                    print(phoneme_)
                    phoneme_ = re.sub('([a-z]{2,6})(r)(\d)', r'\1\3 er5', phoneme_)
                    print(phoneme_)
                
                # <就,PAU>至少只要受一次苦<LAGH,INVL><就,PAU><就不需要再去了,LAGH>
                # ['<就,PAU>', '<至少只要受一次苦,TEXT>', '<LAGHINVL>', '<就,PAU>', '<就不需要再去了,LAGH>']
                text_secs = self.process_text(text)
                # print('---: ', text_secs)

                # 将每一个text块拆分成以汉字或者单词为单位
                # word_secs : [
                #  [['就'], [','], ['PAU']], 
                #  [['至'], ['少'], ['只'], ['要'], ['受'], ['一'], ['次'], ['苦'], [','], ['TEXT']], 
                #  [['LAGHINVL'], ['LAGHINVL']], 
                #  [['就'], [','], ['PAU']], 
                #  [['就'], ['不'], ['需'], ['要'], ['再'], ['去'], ['了'], [','], ['LAGH']]
                # ]
                word_secs = []
                word_sec_num = [0]
                word_num = 0
                for seg in text_secs:
                    seg = seg[1:-1]
                    part_words = []
                    part_words = split_words(seg)
                    part_words = [e for e in part_words if e and e != ' ']
                    if part_words:
                        if len(part_words) == 1:
                            assert part_words[0] in label_2
                            part_words.extend([',', part_words[0]])
                            assert part_words[-1] in (label_1 + label_2)
                        else:
                            assert part_words[-1] in label_1
                        word_secs.append([[e] for e in part_words])
                        num = 0 
                        for e in part_words[:-2]:
                            if e not in self.punctuation:
                                num += 1
                        word_sec_num.append(num)
                        word_num += num

                # pinyin: ['jiu4', 'zhi4', 'shao3', 'zhi3', 'yao4', 'shou4', 'yi2', 'ci4', 'ku3,', 'LAGHINVL', 'jiu4', 'jiu4', 'bu4', 'xu1', 'yao4', 'zai4', 'qu4', 'le5,']
                label_secs = [ seg.strip() for seg in phoneme_.split('/')]
                pinyin = []
                for seg in label_secs:
                    for tmp in self.process_text(seg):
                        tmp = tmp[1:-1]
                        if tmp in label_2:
                            pinyin.append(tmp)
                        else:
                            tmp = tmp[:-5]
                            if re.search(r'[A-Z]', tmp):
                                tmp = tmp.replace(' ', '')
                                tmp = '&'+tmp
                                pinyin.append(tmp)
                            else:
                                pinyin.extend(tmp.split())
                if len(pinyin) != word_num:
                    print(name)
                    print(word_secs)
                    print(pinyin)
                    print(word_num)
                    print(len(pinyin))
                assert len(pinyin) == word_num
                pinyin = ' '.join(pinyin)
                pinyin = self.pinyin_match(pinyin)
                pinyin = pinyin.split()
                assert len(pinyin) == word_num
                
                word_res = []
                pinyin_res = []
                tag_res = []
                index = 0
                index_tag = 0
                for sec in word_secs:
                    assert sec[-2][0] == ','
                    words = sec[:-2]
                    tag = sec[-1][0]
                    
                    for word_ in words:
                        word = word_[0]
                        word_res.append(word)
                        tag_res.append(tag)
                        if word not in self.punctuation:
                            try:
                                if pinyin[index].startswith('&'):
                                    pinyin_res.append(word.lower())
                                else:
                                    pinyin_res.append(pinyin[index])
                                index_tag = index
                            except:
                                print(pinyin_res)
                                print(word_res)
                                print('please check {}'.format(name))
                                return
                            index += 1
                        else:
                            pinyin_res.append(word)
                        # print('***')
                        # print(word_res)
                        # print(tag_res)
                        # print(pinyin_res)
                tokens.extend(tag_res)
                assert len(pinyin) == index_tag + 1
                assert len(word_res) == len(pinyin_res)
                assert len(word_res) == len(tag_res)
                    

                pinyin2id = []
                tag_out = []
                for a,b,c in zip(word_res, pinyin_res, tag_res):
                    if c != 'TEXT':
                        print(a, b, c)
                    if b in label_2:
                        seqid = [self.label2num[b]]
                    else:
                        seqid = self.tokenizer.encode(b)
                    pinyin2id.append(' '.join([str(e) for e in seqid]))
                    tag_out.append(' '.join([c] * len(seqid)))
                    # print(seqid)


                # print(pinyin2id)
                # print(tag_out)
                assert len(pinyin2id) == len(tag_out)
                pinyinid_out = ' 3 '.join(pinyin2id)
                tag_out = ' SPACE '.join(tag_out)
                assert len(pinyinid_out.split()) == len(tag_out.split())


                utt = '{}_{}_{}_{}|data/{}/{}/{}/wav/{}.wav|{}|{}|{}|{}'.format(spk, kind, lang, name,
                    spk, kind, lang, name,
                    spk,
                    lang,
                    text.replace('#1', '').replace('#2', '').replace('#3', '').replace('#4', '.'),
                    ' '.join(pinyin_res),
                    )
                utts.append(utt)
                    
        return utts, tokens


                
# if 1:
if __name__ == '__main__':
    spks = glob.glob('data/*')
    res = []
    tags = []
    g = open('data/train.meta', 'w')

    for spk in spks:
        spk = spk.strip().split('/')[-1]
        text_paths = glob.glob('data/{}/speak/*/text.txt'.format(spk))

        for text_path in text_paths:
            sb = SponBehavior(text_path)
            utts, tokens = sb.get_meta()
            res.extend(utts)
            tags.extend(tokens)

    for utt in res:
        g.write(utt + '\n')
