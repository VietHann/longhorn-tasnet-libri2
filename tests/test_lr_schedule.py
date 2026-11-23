import unittest
import torch
from utils.lr_schedule import make_warmup_cosine_scheduler


class LRSchedulerTests(unittest.TestCase):
    def test_warmup_and_cosine(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([p], lr=.1)
        sch = make_warmup_cosine_scheduler(opt, warmup_steps=3, total_steps=10, min_factor=.01)
        lrs = [opt.param_groups[0]['lr']]
        for _ in range(11):
            p.grad = torch.ones_like(p)
            opt.step()
            sch.step()
            lrs.append(opt.param_groups[0]['lr'])
        self.assertAlmostEqual(lrs[0], .1 / 3)
        self.assertAlmostEqual(lrs[2], .1)
        self.assertAlmostEqual(lrs[3], .1)
        self.assertAlmostEqual(lrs[10], .001)
        self.assertAlmostEqual(lrs[11], .001)

    def test_resume(self):
        p = torch.nn.Parameter(torch.ones(1))
        opt = torch.optim.Adam([p], lr=.1)
        sch = make_warmup_cosine_scheduler(opt, warmup_steps=3, total_steps=10)
        for _ in range(5):
            p.grad = torch.ones_like(p)
            opt.step()
            sch.step()
        opt_state, sched_state = opt.state_dict(), sch.state_dict()
        for _ in range(2):
            p.grad = torch.ones_like(p)
            opt.step()
            sch.step()
        expected_lr = opt.param_groups[0]['lr']

        q = torch.nn.Parameter(torch.ones(1))
        resumed_opt = torch.optim.Adam([q], lr=.1)
        resumed_sched = make_warmup_cosine_scheduler(
            resumed_opt, warmup_steps=3, total_steps=10
        )
        resumed_opt.load_state_dict(opt_state)
        resumed_sched.load_state_dict(sched_state)
        for _ in range(2):
            q.grad = torch.ones_like(q)
            resumed_opt.step()
            resumed_sched.step()
        self.assertAlmostEqual(resumed_opt.param_groups[0]['lr'], expected_lr)


if __name__ == '__main__':
    unittest.main()
