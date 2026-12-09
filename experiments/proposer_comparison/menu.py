"""Token constraints shared by both checkpoint families."""
import json
from language import RULES

class Menu:
    """Token-level JSON array automaton; allows zero to ten unique nominations."""
    def __init__(self, tokenizer, input_length, eos):
        self.start=input_length
        self.eos=eos
        def encode(s):
            return tuple(tokenizer.encode(s,add_special_tokens=False))
        self.open=encode('[')
        self.close=encode(']')
        self.comma=encode(',')
        self.entries={s:encode(json.dumps(s)) for s in RULES}
        assert len(set(self.entries.values()))==len(RULES)

    def __call__(self, batch_id, input_ids):
        remaining=tuple(input_ids[self.start:].tolist())
        used=set()
        phase='open'
        while True:
            if phase=='done':
                assert not remaining
                return [self.eos]
            if phase=='open':
                options={'open':self.open}
            elif phase=='after':
                options={'end':self.close}
                if len(used)<10:
                    options['comma']=self.comma
            else:
                options={s:seq for s,seq in self.entries.items() if s not in used}
                if phase=='first':
                    options['end']=self.close
            completed=[(k,seq) for k,seq in options.items() if remaining[:len(seq)]==seq]
            if not completed:
                allowed={seq[len(remaining)] for seq in options.values()
                         if len(seq)>len(remaining) and seq[:len(remaining)]==remaining}
                assert allowed
                return sorted(allowed)
            assert len(completed)==1
            key,seq=completed[0]
            remaining=remaining[len(seq):]
            if key=='open':
                phase='first'
            elif key=='comma':
                phase='next'
            elif key=='end':
                phase='done'
            else:
                used.add(key)
                phase='after'
