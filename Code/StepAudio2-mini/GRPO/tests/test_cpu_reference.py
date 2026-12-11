"""Reference scoring cannot alter the current model, accumulated gradients or reference."""
import unittest
import torch
from step_grpo.optim.cpu_reference import CPUReference


class CPUReferenceTests(unittest.TestCase):
    def test_original_reference_restores_current_weights_and_gradients_even_on_error(self):
        p=torch.nn.Parameter(torch.tensor([1.,2.]))
        ref=CPUReference([('weight',p)])
        with torch.no_grad():p.add_(3)
        p.grad=torch.tensor([.5,-.5])
        with torch.no_grad():
            with ref.score([('weight',p)]):
                self.assertTrue(torch.equal(p,torch.tensor([1.,2.])))
            self.assertTrue(torch.equal(p,torch.tensor([4.,5.])))
            with self.assertRaisesRegex(RuntimeError,'synthetic'):
                with ref.score([('weight',p)]):
                    raise RuntimeError('synthetic')
        self.assertTrue(torch.equal(p,torch.tensor([4.,5.])))
        self.assertTrue(torch.equal(p.grad,torch.tensor([.5,-.5])))
        self.assertTrue(ref.audit())
        with self.assertRaises(RuntimeError):
            with ref.score([('weight',p)]):pass

    def test_reference_keeps_initial_bfloat16_values_after_student_upcast_and_update(self):
        module=torch.nn.Linear(2,1,bias=False,dtype=torch.bfloat16)
        reference=CPUReference(module.named_parameters())
        original=module.weight.detach().float().clone()
        module.float()
        with torch.no_grad():
            module.weight.add_(.000001)
            current=module.weight.detach().clone()
            with reference.score(module.named_parameters()):
                self.assertTrue(torch.equal(module.weight,original))
            self.assertTrue(torch.equal(module.weight,current))
        self.assertTrue(reference.audit())


if __name__=='__main__':unittest.main()
