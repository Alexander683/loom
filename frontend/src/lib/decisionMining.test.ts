// A source's decision mining prints one way on every surface: the card's lines are held to
// the vectors the CLI's test reads, sdk/testdata/mining_view_lines.json.
import { describe, expect, it } from "vitest";
import { repositoryText } from "../test/opNames";
import {
  type MiningView,
  miningAppliedLine,
  miningChoiceBody,
  miningLines,
  ROLLING_MINING_QUESTION,
  ROLLING_MINING_WARNING,
  spanWords,
  usdWords,
} from "./decisionMining";

type Vector = { case: string; view: MiningView; lines: string[] };
// null in a frontend-only checkout, which has no sdk tree.
const vectorText = await repositoryText("sdk", "testdata/mining_view_lines.json");
const vectors = vectorText === null ? null : (JSON.parse(vectorText) as Vector[]);
const questionText = await repositoryText("sdk", "testdata/rolling_mining_question.json");

describe("the rolling question", () => {
  // Fails when the card warns or asks otherwise than `loom knowledge source update --mining`.
  it("is the CLI's", () => {
    if (questionText === null) return;
    expect({ warning: ROLLING_MINING_WARNING, question: ROLLING_MINING_QUESTION }).toEqual(JSON.parse(questionText));
  });
});

describe("miningLines", () => {
  // Fails when the card words a view otherwise than `loom knowledge source inspect`.
  it("prints every vector's lines", () => {
    if (vectors === null) return;
    expect(vectors.length).toBeGreaterThan(0);
    for (const { case: name, view, lines } of vectors) expect(miningLines(view), name).toEqual(lines);
  });

  it("words a reason a newer server sends as the switch alone", () => {
    const view: MiningView = {
      mine_decisions: true,
      origin: "chat",
      default_reason: "later",
      select: [],
      exclude: [],
      daily_budget_usd: 25,
      daily_budget_default: true,
      spent_today_usd: 0,
      queued: 0,
      pending: 0,
      discovering: false,
      quiet_period_s: 60,
      quiet_period_default: false,
    };
    expect(miningLines(view)).toEqual([
      "Decision mining: on.",
      "Mines everything",
      "Daily budget: $25 (deployment default)",
      "Spent today (UTC): $0",
      "Quiet period: 1 min",
    ]);
  });
});

describe("the words of an amount and a span", () => {
  it("prints whole dollars bare and cents with two places", () => {
    expect(usdWords(25)).toBe("$25");
    expect(usdWords(3.1)).toBe("$3.10");
    expect(usdWords(undefined)).toBe("$0");
  });

  it("prints hours and minutes, and seconds under one", () => {
    expect(spanWords(21_600)).toBe("6 h");
    expect(spanWords(5_400)).toBe("1 h 30 min");
    expect(spanWords(120)).toBe("2 min");
    expect(spanWords(30)).toBe("30 s");
  });
});

describe("the add form's mining choice", () => {
  // Fails when the default sends a value the server would store as chosen.
  it("sends nothing for the default and the switch for On and Off", () => {
    expect(miningChoiceBody("default")).toEqual({});
    expect(miningChoiceBody("on")).toEqual({ mine_decisions: true });
    expect(miningChoiceBody("off")).toEqual({ mine_decisions: false });
  });

  it("words the default the server took, and nothing for one the add sent", () => {
    const applied = (served: boolean) => [{ field: "mine_decisions", requested: null, served }];
    expect(miningAppliedLine({ applied: applied(true), mining_origin: "meeting" })).toBe(
      "Decision mining: on by default for meeting sources, whose decision quality check passed",
    );
    expect(miningAppliedLine({ applied: applied(false), mining_origin: "issue" })).toBe(
      "Decision mining: off by default for issue sources until their decision quality check passes",
    );
    const rolling = [{ field: "mine_decisions", requested: null, served: false, reason: "rolling" }];
    expect(miningAppliedLine({ applied: rolling, mining_origin: "document" })).toBe(
      "Decision mining: off by default for a source that keeps copies for a limited window",
    );
    expect(miningAppliedLine({ applied: [] })).toBe("");
    expect(miningAppliedLine({})).toBe("");
  });
});
