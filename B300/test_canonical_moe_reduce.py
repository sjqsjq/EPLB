import unittest
import torch
from B300.canonical_moe_reduce import SlotContributions,add_slot


class CanonicalReductionTest(unittest.TestCase):
    def test_source_order_is_layout_independent(self):
        generator=torch.Generator().manual_seed(31)
        experts=torch.randn(4,3,32,generator=generator).to(torch.bfloat16)
        weights=torch.softmax(torch.randn(3,4,generator=generator),dim=1)
        outputs=[]
        # Each top-k slot belongs to exactly one rank; rank assignments change.
        for placement in ((0,0,1,1),(1,0,1,0)):
            acc=None
            for slot in range(4):
                payloads=[]
                for rank in range(2):
                    local=torch.full((3,4),-1,dtype=torch.long)
                    local[:,slot]=0 if placement[slot]==rank else -1
                    indices=torch.zeros_like(local);indices[:,slot]=torch.arange(3)
                    payloads.append(SlotContributions(experts[slot],local,indices).payload(slot))
                combined=(payloads[0].float()+payloads[1].float()).to(torch.bfloat16)
                acc=add_slot(acc,combined,weights,slot)
            outputs.append(acc.to(torch.bfloat16))
        torch.testing.assert_close(*outputs,rtol=0,atol=0)

    def test_empty_payload_and_invalid_index(self):
        local=torch.full((2,2),-1,dtype=torch.long)
        item=SlotContributions(torch.empty((0,32),dtype=torch.bfloat16),local,torch.zeros_like(local))
        self.assertEqual(item.payload(0).shape,(2,32));self.assertEqual(item.payload(0).count_nonzero(),0)
        local[0,0]=1
        with self.assertRaises(RuntimeError):item.payload(0)


if __name__=='__main__': unittest.main()
