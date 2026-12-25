import unittest

import torch

from engine import speculative
from engine.core import Engine, generate
from engine.model import GPT, Config
from engine.sampling import Sampler
from engine.server import Request, Server
from engine.tokenizer import END, Tokenizer

TARGET = Config(vocab=10, width=32, layers=2, heads=4, context=32, hidden=48)
DRAFT = Config(vocab=10, width=16, layers=1, heads=2, context=32, hidden=24)
GREEDY = Sampler(temperature=0)


def sharp(config, seed):
    """A random model with opinions: large random weights, so that predictions are neither uniform nor a copy of the input."""
    torch.manual_seed(seed)
    model = GPT(config).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() >= 2:
                p.normal_(0, 1.0 if name == "embed.weight" else 0.35)
    return model


def argmax(logits):
    return logits.argmax()


class Caching(unittest.TestCase):
    def setUp(self):
        self.model = sharp(TARGET, 0)
        self.x = torch.randint(0, 10, (3, 24), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            self.full = self.model(self.x)[0]

    def test_any_chunking_gives_the_full_models_logits(self):
        for cuts in ((24,), (1,) * 24, (7, 1, 16), (5, 5, 5, 9)):
            engine, start, parts = Engine(self.model, 3), 0, []
            for size in cuts:
                parts.append(engine.forward(self.x[:, start:start + size]))
                start += size
            torch.testing.assert_close(torch.cat(parts, 1), self.full, atol=1e-4, rtol=1e-4)
            self.assertEqual(engine.length.tolist(), [24, 24, 24])

    def test_weights_stored_the_other_way_round_change_nothing(self):
        for flip in (True, False):
            engine = Engine(self.model, 3, flip=flip)
            many, one = engine.forward(self.x[:, :23]), engine.forward(self.x[:, 23:])          # many rows, then one row each
            torch.testing.assert_close(torch.cat([many, one], 1), self.full, atol=1e-4, rtol=1e-4)
        single = Engine(self.model, 1)
        torch.testing.assert_close(torch.cat([single.forward(self.x[:1, :1]), single.forward(self.x[:1, 1:2])], 1),
                                   self.full[:1, :2], atol=1e-4, rtol=1e-4)                         # one row at a time
        with torch.no_grad():
            self.model.blocks[0].ffn.down.weight.mul_(2.0)                                       # a changed weight is copied again
            changed = self.model(self.x)[0]
        torch.testing.assert_close(Engine(self.model, 3).forward(self.x), changed, atol=1e-4, rtol=1e-4)

    def test_rows_of_different_lengths(self):
        engine, counts = Engine(self.model, 5), torch.tensor([5, 9, 2])
        logits = engine.forward(self.x[:, :9], slots=[4, 0, 2], counts=counts)
        for i, n in enumerate(counts):
            torch.testing.assert_close(logits[i, :n], self.full[i, :n], atol=1e-4, rtol=1e-4)
        self.assertEqual(engine.length.tolist(), [9, 0, 2, 0, 5])
        more = engine.forward(torch.stack([self.x[0, 5:8], self.x[2, 2:5]]), slots=[4, 2])       # two of them carry on
        torch.testing.assert_close(more[0], self.full[0, 5:8], atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(more[1], self.full[2, 2:5], atol=1e-4, rtol=1e-4)

    def test_rewinding(self):
        engine = Engine(self.model, 1)
        engine.forward(self.x[:1, :10])
        engine.rewind(0, 6)
        other = torch.cat([self.x[:1, :6], self.x[1:2, 6:12]], 1)
        with torch.no_grad():
            expected = self.model(other)[0]
        torch.testing.assert_close(engine.forward(other[:, 6:]), expected[:, 6:], atol=1e-4, rtol=1e-4)

    def test_sharing_a_prefix(self):
        engine = Engine(self.model, 3)
        engine.forward(self.x[:1, :8], slots=[0])
        saved = engine.snapshot(0)
        engine.forward(self.x[:1, 8:20], slots=[0])                                              # slot 0 moves on
        engine.restore(2, saved)
        other = torch.cat([self.x[:1, :8], self.x[1:2, 8:14]], 1)
        with torch.no_grad():
            expected = self.model(other)[0]
        torch.testing.assert_close(engine.forward(other[:, 8:], slots=[2]), expected[:, 8:], atol=1e-4, rtol=1e-4)
        engine.release(0)
        engine.forward(self.x[2:3, :12], slots=[0])                                             # slot 0 is reused for another prompt
        engine.restore(1, saved)                                                                 # the snapshot is a copy: it has not changed
        torch.testing.assert_close(engine.forward(other[:, 8:], slots=[1]), expected[:, 8:], atol=1e-4, rtol=1e-4)

    def test_a_full_cache_is_an_error(self):
        engine = Engine(self.model, 1, capacity=8)
        engine.forward(self.x[:1, :8])
        with self.assertRaises(ValueError):
            engine.forward(self.x[:1, 8:9])
        with self.assertRaises(ValueError):
            Engine(self.model, 1, capacity=64)

    def test_generation_with_and_without_the_cache(self):
        cached = generate(self.model, [1, 2, 3], 20, argmax)
        self.assertEqual(cached, generate(self.model, [1, 2, 3], 20, argmax, cache=False))
        self.assertGreater(len(set(cached)), 2)
        stop = cached[4]
        self.assertEqual(generate(self.model, [1, 2, 3], 20, argmax, end=stop), cached[:cached.index(stop) + 1])


class Sampling(unittest.TestCase):
    LOGITS = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()

    def test_filters(self):
        torch.testing.assert_close(Sampler().distribution(self.LOGITS), torch.tensor([0.5, 0.3, 0.15, 0.05]).double())
        self.assertEqual(GREEDY.distribution(self.LOGITS).tolist(), [1, 0, 0, 0])
        torch.testing.assert_close(Sampler(top_k=2).distribution(self.LOGITS), torch.tensor([0.625, 0.375, 0, 0]).double())
        torch.testing.assert_close(Sampler(top_p=0.8).distribution(self.LOGITS), torch.tensor([0.625, 0.375, 0, 0]).double())
        self.assertEqual(Sampler(top_p=0.5).distribution(self.LOGITS).tolist(), [1, 0, 0, 0])
        self.assertEqual((Sampler(top_p=0.81).distribution(self.LOGITS) > 0).tolist(), [True, True, True, False])
        sharper = Sampler(temperature=0.5).distribution(self.LOGITS)
        torch.testing.assert_close(sharper, torch.tensor([0.25, 0.09, 0.0225, 0.0025]).double() / 0.365)

    def test_repetition_penalty(self):
        logits = torch.tensor([2.0, -1.0, 0.5])
        plain, penalised = Sampler().distribution(logits), Sampler(repetition_penalty=2.0).distribution(logits, history=[0, 1, 1])
        torch.testing.assert_close(penalised, torch.tensor([1.0, -2.0, 0.5]).double().softmax(0))
        self.assertTrue(penalised[0] < plain[0] and penalised[1] < plain[1] and penalised[2] > plain[2])

    def test_draws_follow_the_distribution(self):
        g = torch.Generator().manual_seed(0)
        draws = torch.stack([Sampler()(self.LOGITS.expand(1000, 4), g) for _ in range(20)]).reshape(-1)
        torch.testing.assert_close(torch.bincount(draws, minlength=4) / 20000, torch.tensor([0.5, 0.3, 0.15, 0.05]), atol=0.012, rtol=0)


class Speculation(unittest.TestCase):
    def setUp(self):
        self.target, self.draft = sharp(TARGET, 0), sharp(DRAFT, 1)

    def test_one_checked_guess_is_distributed_as_the_target(self):
        g = torch.Generator().manual_seed(0)
        p = torch.tensor([0.5, 0.3, 0.15, 0.05, 0.0]).double()
        q = torch.tensor([0.1, 0.1, 0.4, 0.0, 0.4]).double()
        counts, kept = torch.zeros(5), 0
        for _ in range(20000):
            x = int(torch.multinomial(q, 1, generator=g))
            new = speculative.check(p, q, x, g)
            counts[x if new is None else new] += 1
            kept += new is None
        torch.testing.assert_close(counts / 20000, p.float(), atol=0.012, rtol=0)
        self.assertAlmostEqual(kept / 20000, torch.minimum(p, q).sum().item(), delta=0.012)       # acceptance = overlap of p and q

    def test_greedy_output_is_the_targets_own(self):
        alone = generate(self.target, [1, 2, 3], 24, argmax)
        for gamma in (1, 2, 3, 5, 8):
            report = speculative.generate(Engine(self.target), Engine(self.draft), [1, 2, 3], 24, GREEDY, gamma)
            self.assertEqual(report.tokens, alone)
            self.assertLess(report.acceptance, 1.0)                                               # the draft was wrong at times
            self.assertLessEqual(report.target_calls, 24)
            self.assertTrue(report.accepted <= report.checked <= report.proposed)
            self.assertLessEqual(report.checked - report.accepted, report.target_calls)           # at most one rejection a pass
            if gamma == 1:
                self.assertEqual(report.checked, report.proposed)                                 # one guess a pass is always checked
            else:
                self.assertLess(report.checked, report.proposed)                                  # guesses after a rejection are not
        same = speculative.generate(Engine(self.target), Engine(self.target), [1, 2, 3], 24, GREEDY, 4)
        self.assertEqual((same.tokens, same.acceptance, same.target_calls), (alone, 1.0, 5))      # a perfect draft: 5 tokens per call

    def test_sampled_output_is_distributed_as_the_targets(self):
        """Three tokens after a prompt, 3,000 times: the pairs of first two tokens match the target's exact joint
        distribution as closely as 3,000 draws from that distribution itself do, and the draft alone does not."""
        sampler, prompt, n = Sampler(temperature=1.5), [1, 2, 3], 3000
        with torch.no_grad():
            first = sampler.distribution(self.target(torch.tensor([prompt]))[0][0, -1])
            second = torch.stack([sampler.distribution(self.target(torch.tensor([prompt + [a]]))[0][0, -1]) for a in range(10)])
            exact = (first[:, None] * second).reshape(-1)
        g = torch.Generator().manual_seed(0)

        def distance(pairs):
            return 0.5 * (torch.bincount(pairs, minlength=100) / len(pairs) - exact).abs().sum().item()
        target, draft = Engine(self.target), Engine(self.draft)
        found, accepted = [], 0
        for _ in range(n):
            report = speculative.generate(target, draft, prompt, 3, sampler, gamma=2, generator=g)
            found.append(report.tokens[0] * 10 + report.tokens[1])
            accepted += report.accepted
        honest = distance(torch.multinomial(exact, n, replacement=True, generator=g))
        draft_only = distance(torch.tensor([10 * a + b for a, b in (generate(self.draft, prompt, 2, lambda z: sampler(z, g)) for _ in range(n))]))
        self.assertLess(distance(torch.tensor(found)), 1.4 * honest)
        self.assertGreater(draft_only, 3 * honest)
        self.assertTrue(0.1 * n < accepted < 1.9 * n)                                              # some guesses kept, some not

    def test_stops_at_the_end_token_and_at_the_limit(self):
        alone = generate(self.target, [1, 2, 3], 24, argmax)
        stop = alone[5]
        report = speculative.generate(Engine(self.target), Engine(self.draft), [1, 2, 3], 24, GREEDY, 4, end=stop)
        self.assertEqual(report.tokens, alone[:alone.index(stop) + 1])
        full = speculative.generate(Engine(self.target), Engine(self.draft), [1, 2, 3], 100, GREEDY, 4)
        self.assertEqual(len(full.tokens), 32 - 3)


class Serving(unittest.TestCase):
    def setUp(self):
        self.model = sharp(TARGET, 0)
        g = torch.Generator().manual_seed(2)
        self.jobs = [(torch.randint(0, 10, (int(n),), generator=g).tolist(), int(m)) for n, m in zip([3, 8, 1, 5, 12, 2, 6], [9, 2, 14, 1, 6, 11, 4])]

    def requests(self, arrivals=None):
        return [Request(list(p), m, 0.0 if arrivals is None else arrivals[i]) for i, (p, m) in enumerate(self.jobs)]

    def test_batching_never_changes_an_answer(self):
        alone = [generate(self.model, p, m, argmax) for p, m in self.jobs]
        for policy, slots in (("continuous", 3), ("static", 3), ("continuous", 1), ("continuous", 8)):
            done = Server(Engine(self.model, slots), GREEDY).serve(self.requests(), policy)
            self.assertEqual([r.output for r in done], alone)
            self.assertTrue(all(r.finished is not None and r.first_token <= r.finished for r in done))

    def test_the_clock(self):
        """Every engine call takes one second. Three requests for 1, 3 and 2 tokens, two slots."""
        ticks = iter(range(1000))
        jobs = [Request([1, 2], 1), Request([3], 3), Request([4, 5, 6], 2)]
        Server(Engine(self.model, 2), GREEDY, timer=lambda: next(ticks)).serve(jobs, "continuous")
        self.assertEqual([(r.first_token, r.finished) for r in jobs], [(1, 1), (1, 4), (2, 3)])
        ticks = iter(range(1000))
        jobs = [Request([1, 2], 1), Request([3], 3), Request([4, 5, 6], 2)]
        Server(Engine(self.model, 2), GREEDY, timer=lambda: next(ticks)).serve(jobs, "static")
        self.assertEqual([(r.first_token, r.finished) for r in jobs], [(1, 1), (1, 3), (4, 5)])      # the third waits for the batch

    def test_arrivals_and_idle_time(self):
        ticks = iter(range(1000))
        jobs = [Request([1], 2, arrival=10.0), Request([2], 1, arrival=0.5)]
        server = Server(Engine(self.model, 2), GREEDY, timer=lambda: next(ticks))
        server.serve(jobs)
        self.assertEqual((jobs[1].first_token, jobs[1].finished), (1.5, 1.5))
        self.assertEqual((jobs[0].first_token, jobs[0].finished), (11.0, 12.0))

    def test_end_token_and_full_cache(self):
        alone = generate(self.model, [1, 2, 3], 20, argmax)
        stop = alone[3]
        done = Server(Engine(self.model, 2), GREEDY, end=stop).serve([Request([1, 2, 3], 20)])
        self.assertEqual(done[0].output, alone[:alone.index(stop) + 1])
        long = Server(Engine(self.model, 1, capacity=10), GREEDY).serve([Request([1, 2, 3], 50)])
        self.assertEqual(len(long[0].output), 7)


class Basics(unittest.TestCase):
    def test_tokenizer_round_trip(self):
        text = "Once upon a time there was a cat. " * 5 + END + "The end."
        tokenizer = Tokenizer.train(text, 280)
        self.assertEqual(tokenizer.decode(tokenizer.encode(text)), text)

    def test_the_future_is_hidden(self):
        model = sharp(TARGET, 0)
        a = torch.randint(0, 10, (2, 16))
        b = a.clone()
        b[:, 10:] = (b[:, 10:] + 1) % 10
        with torch.no_grad():
            torch.testing.assert_close(model(a)[0][:, :10], model(b)[0][:, :10])


if __name__ == "__main__":
    unittest.main()
