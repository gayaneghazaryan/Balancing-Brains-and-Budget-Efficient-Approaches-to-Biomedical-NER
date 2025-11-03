import os
import unittest
import torch

from NER.document import write_document
from NER.trainer import Trainer, TrainingConfig


class TestTraining(unittest.TestCase):

    wanted_output = "\
BRCA1	|O\n\
is	|O\n\
secreted	|O\n\
and	|O\n\
exhibits	|O\n\
properties	|O\n\
of	|O\n\
a	|O\n\
granin.	|O\n\
Germline	|O\n\
mutations	|O\n\
in	|O\n\
BRCA1	|O\n\
are	|O\n\
responsible	|O\n\
for	|O\n\
most	|O\n\
cases	|O\n\
of	|O\n\
inherited	|B-DISEASE\n\
breast	|O\n\
and	|I-DISEASE\n\
ovarian	|I-DISEASE\n\
cancer	|I-DISEASE\n\
.	|O\n\
However	|O\n\
,	|O\n\
the	|O\n\
function	|O\n\
of	|O\n\
the	|O\n\
BRCA1	|O\n\
protein	|O\n\
has	|O\n\
remained	|O\n\
elusive	|O\n\
.	|O\n\
We	|O\n\
now	|O\n\
show	|O\n\
that	|O\n\
BRCA1	|O\n\
encodes	|O\n\
a	|O\n\
190-kD	|O\n\
protein	|O\n\
with	|O\n\
sequence	|O\n\
homology	|O\n\
and	|O\n\
biochemical	|O\n\
analog"

    def test(self):
        torch.manual_seed(42)
        torch.set_default_device("cpu")
        torch.use_deterministic_algorithms(True)
        if not os.path.exists("../data-disease/train.iob") or not os.path.exists("../data-disease/dev.iob"):
            self.skipTest("Disease datasets not found under ../data-disease")
        _, predictions, _ = Trainer(silent=True).run(TrainingConfig(
            name="test_training", model="slp", feature_set="word", epochs=2))

        self.assertEqual(write_document(predictions)[:500], self.wanted_output)


if __name__ == '__main__':
    unittest.main()
