from aigym.harness import check


class Script:
    """A fake model: returns canned replies in order and records what it was shown."""

    def __init__(self, replies, repeat_last=False):
        self.replies, self.repeat_last, self.seen = list(replies), repeat_last, []

    def __call__(self, messages):
        self.seen.append([dict(x) for x in messages])
        if len(self.replies) == 1 and self.repeat_last:
            return self.replies[0]
        check(self.replies, "the model was called again after it already gave a final answer")
        return self.replies.pop(0)


def _eq(got, want, what):
    check(got == want, f"{what}:\n  got : {got!r}\n  want: {want!r}")


def _contents(out):
    return [x["content"] for x in out["transcript"]]


def test_direct_final_answer(m):
    """stops at once when the model answers"""
    model = Script(["Thought: this is easy.\nFinal Answer: 4"])
    out = m.run_react(model, {}, "What is 2+2?")
    _eq(out["answer"], "4", "answer")
    _eq(out["steps"], 1, "steps")
    _eq(out["transcript"], [{"role": "user", "content": "What is 2+2?"},
                            {"role": "assistant", "content": "Thought: this is easy.\nFinal Answer: 4"}], "transcript")


def test_tool_round_trip(m):
    """runs the action and feeds the observation back to the model"""
    model = Script(["Thought: need data.\nAction: weather\nAction Input: Paris",
                    "Final Answer: 18C in Paris, take a jacket."])
    out = m.run_react(model, {"weather": lambda c: f"18C in {c}"}, "Weather in Paris?")
    _eq(out["answer"], "18C in Paris, take a jacket.", "answer")
    _eq(out["steps"], 2, "steps")
    _eq(_contents(out), ["Weather in Paris?", "Thought: need data.\nAction: weather\nAction Input: Paris",
                         "Observation: 18C in Paris", "Final Answer: 18C in Paris, take a jacket."], "transcript")
    _eq([x["role"] for x in out["transcript"]], ["user", "assistant", "user", "assistant"], "roles")
    _eq(model.seen[1][-1]["content"], "Observation: 18C in Paris", "last message the model saw on step 2")


def test_quoted_input(m):
    """strips one pair of surrounding quotes from the action input"""
    got = []
    tools = {"search": lambda q: got.append(q) or "ok"}
    model = Script(['Action: search\nAction Input: "best ramen in Tokyo"',
                    "Action: search\nAction Input: 'it''s fine'",
                    "Action: search\nAction Input:    plain text   ",
                    "Final Answer: done"])
    m.run_react(model, tools, "q")
    _eq(got, ["best ramen in Tokyo", "it''s fine", "plain text"], "inputs the tool received")


def test_bad_tools_become_observations(m):
    """unknown tools and tool crashes are observations; the loop goes on"""
    def weather(city):
        raise ValueError(f"no station near {city}")
    model = Script(["Action: wether\nAction Input: Oslo", "Action: weather\nAction Input: Oslo",
                    "Final Answer: I could not get the weather."])
    out = m.run_react(model, {"weather": weather, "clock": lambda _: "12:00"}, "Weather in Oslo?")
    c = _contents(out)
    _eq(c[2], "Observation: unknown tool 'wether'. Available tools: clock, weather", "unknown-tool observation")
    _eq(c[4], "Observation: error: ValueError: no station near Oslo", "tool-error observation")
    _eq(out["answer"], "I could not get the weather.", "answer")
    _eq(out["steps"], 3, "steps")


def test_unparseable_reply(m):
    """a reply with no action and no answer gets a format reminder and costs a step"""
    model = Script(["Paris, I think.", "Final Answer: Paris"])
    out = m.run_react(model, {}, "Capital of France?")
    c = _contents(out)
    check(len(c) == 4, f"expected 4 messages (question, reply, reminder, answer), got {len(c)}: {c}")
    check(c[2].startswith("Observation:") and "Final Answer" in c[2],
          f"the reminder should start with 'Observation:' and mention 'Final Answer'; got {c[2]!r}")
    _eq((out["answer"], out["steps"]), ("Paris", 2), "(answer, steps)")


def test_max_steps(m):
    """gives up after max_steps model calls with answer None"""
    model = Script(["Action: search\nAction Input: more"], repeat_last=True)
    out = m.run_react(model, {"search": lambda q: "nothing new"}, "Find it", max_steps=3)
    _eq(len(model.seen), 3, "number of model calls")
    _eq(out["answer"], None, "answer")
    _eq(out["steps"], 3, "steps")
    _eq(len(out["transcript"]), 7, "transcript length (question + 3 x (reply, observation))")


def test_hallucinated_observation_is_cut(m):
    """text the model invents after its action never enters the history"""
    model = Script(["Thought: search.\nAction: search\nAction Input: capital of Australia\n"
                    "Observation: Sydney\nThought: great.", "Final Answer: Canberra"])
    out = m.run_react(model, {"search": lambda q: "Canberra"}, "Capital of Australia?")
    c = _contents(out)
    _eq(c[1], "Thought: search.\nAction: search\nAction Input: capital of Australia", "stored assistant message")
    _eq(c[2], "Observation: Canberra", "real observation")
    check(all("Sydney" not in x for x in model.seen[1]), "the invented 'Observation: Sydney' reached the model")


def test_action_before_answer_wins(m):
    """if the action comes first, run it instead of trusting the made-up answer"""
    seen = []
    model = Script(["Action: calc\nAction Input: 17*23\nFinal Answer: 400", "Final Answer: 391"])
    out = m.run_react(model, {"calc": lambda e: seen.append(e) or 391}, "17*23?")
    _eq(seen, ["17*23"], "calc calls")
    _eq(out["answer"], "391", "answer")
    _eq(out["steps"], 2, "steps")
