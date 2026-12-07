const form = document.querySelector("#calculator-form");
const errorBox = document.querySelector("#form-error");
const results = document.querySelector("#results");

const example = {
  targets: "0.9, 0.1; 0.1, 0.9",
  feasible: "0.88, 0.12; 0.12, 0.88",
  baseline: "0.9, 0.1; 0.1, 0.9",
  action: "0.88, 0.12; 0.12, 0.88",
  actual: "0.5, 0.5",
  revealed: "0.5, 0.5"
};

function readMatrix(id, label) {
  const raw = document.querySelector(`#${id}`).value.trim();
  if (!raw) throw new Error(`${label} is required.`);
  const rows = raw.split(/[;\n]+/).map((row) => row.trim()).filter(Boolean);
  if (rows.length === 0) throw new Error(`${label}: enter at least one row.`);
  const matrix = rows.map((row, rowIndex) => {
    const cells = row.split(",").map((value) => value.trim());
    if (cells.some((value) => value === "")) {
      throw new Error(`${label}, row ${rowIndex + 1}: enter a probability for every outcome.`);
    }
    const values = cells.map(Number);
    if (values.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) {
      throw new Error(`${label}, row ${rowIndex + 1}: enter probabilities from 0 to 1.`);
    }
    if (Math.abs(values.reduce((sum, value) => sum + value, 0) - 1) > 1e-6) {
      throw new Error(`${label}, row ${rowIndex + 1}: probabilities must sum to 1.`);
    }
    return values;
  });
  const width = matrix[0].length;
  if (width < 2 || matrix.some((row) => row.length !== width)) {
    throw new Error(`${label}: each row must have the same number of at least two outcomes.`);
  }
  return matrix;
}

function readVector(id, label) {
  const raw = document.querySelector(`#${id}`).value.trim();
  if (!raw) throw new Error(`${label} is required.`);
  const cells = raw.split(",").map((value) => value.trim());
  if (cells.some((value) => value === "")) {
    throw new Error(`${label}: enter a probability for every point of view.`);
  }
  const vector = cells.map(Number);
  if (vector.some((value) => !Number.isFinite(value) || value < 0 || value > 1)) {
    throw new Error(`${label}: enter probabilities from 0 to 1.`);
  }
  if (Math.abs(vector.reduce((sum, value) => sum + value, 0) - 1) > 1e-6) {
    throw new Error(`${label}: probabilities must sum to 1.`);
  }
  return vector;
}

function assertSameShape(a, b, label) {
  if (a.length !== b.length || a.some((row, index) => row.length !== b[index].length)) {
    throw new Error(`${label}: the matrices must have the same number of frames and outcomes.`);
  }
}

function entropy(probabilities) {
  return -probabilities.reduce((sum, p) => sum + (p > 0 ? p * Math.log2(p) : 0), 0);
}

function forwardKl(q, p) {
  let divergence = 0;
  for (let index = 0; index < q.length; index += 1) {
    if (q[index] > 0 && p[index] === 0) return Infinity;
    if (q[index] > 0) divergence += q[index] * Math.log2(q[index] / p[index]);
  }
  return Math.max(0, divergence);
}

function jensenShannon(p, q) {
  const midpoint = p.map((value, index) => (value + q[index]) / 2);
  return (forwardKl(p, midpoint) + forwardKl(q, midpoint)) / 2;
}

function channelCapacity(channel) {
  const outputCount = channel[0].length;
  let input = Array(channel.length).fill(1 / channel.length);
  let capacity = 0;
  for (let iteration = 0; iteration < 10_000; iteration += 1) {
    const output = Array(outputCount).fill(0);
    channel.forEach((row, frame) => row.forEach((p, outcome) => {
      output[outcome] += input[frame] * p;
    }));
    const divergences = channel.map((row) => row.reduce((sum, p, outcome) => {
      if (p === 0) return sum;
      return sum + p * Math.log2(p / output[outcome]);
    }, 0));
    const nextCapacity = Math.max(...divergences);
    const weights = input.map((probability, frame) => probability * 2 ** divergences[frame]);
    const total = weights.reduce((sum, value) => sum + value, 0);
    const nextInput = weights.map((value) => value / total);
    const delta = Math.max(...nextInput.map((value, index) => Math.abs(value - input[index])));
    input = nextInput;
    capacity = nextCapacity;
    if (delta < 1e-12) break;
  }
  return capacity;
}

function normalizedForeclosure(target, feasible) {
  const divergence = forwardKl(target, feasible);
  const targetEntropy = entropy(target);
  if (targetEntropy === 0) return divergence === 0 ? 0 : Infinity;
  return divergence / targetEntropy;
}

function format(value, digits = 4) {
  return Number.isFinite(value) ? value.toFixed(digits) : "∞";
}

function calculate() {
  const targets = readMatrix("targets", "Co-admissible target distributions");
  const feasible = readMatrix("feasible", "Post-action feasible distributions");
  const baseline = readMatrix("baseline-channel", "Baseline channel");
  const action = readMatrix("action-channel", "Post-action channel");
  const actual = readVector("actual-frames", "Actual post-action frame distribution");
  const revealed = readVector("revealed-frames", "Frame distribution after disclosure");

  assertSameShape(targets, feasible, "Target and feasible distributions");
  assertSameShape(baseline, action, "Baseline and post-action channels");
  assertSameShape(targets, baseline, "Outcome and channel matrices");
  if (actual.length !== revealed.length || actual.length !== targets.length) {
    throw new Error("Frame distributions must contain one probability for each frame.");
  }

  const frameResults = targets.map((target, index) => ({
    divergence: forwardKl(target, feasible[index]),
    targetEntropy: entropy(target),
    foreclosure: normalizedForeclosure(target, feasible[index])
  }));
  const foreclosure = Math.max(...frameResults.map((item) => item.foreclosure));
  const baselineCapacity = channelCapacity(baseline);
  const rawActionCapacity = channelCapacity(action);
  const capture = jensenShannon(actual, revealed);
  const genuineAuthorship = Math.max(0, rawActionCapacity - capture);
  const authorshipDeficit = baselineCapacity === 0 && genuineAuthorship === 0
    ? 0
    : genuineAuthorship === 0
      ? Infinity
      : baselineCapacity / genuineAuthorship - 1;
  const regret = foreclosure + authorshipDeficit;
  const infinite = !Number.isFinite(regret);
  const hasAlternative = document.querySelector("#finite-alternative").checked;

  render({
    frameResults,
    foreclosure,
    baselineCapacity,
    rawActionCapacity,
    capture,
    genuineAuthorship,
    authorshipDeficit,
    regret,
    infinite,
    hasAlternative
  });
}

function render(result) {
  const {
    frameResults,
    foreclosure,
    baselineCapacity,
    rawActionCapacity,
    capture,
    genuineAuthorship,
    authorshipDeficit,
    regret,
    infinite,
    hasAlternative
  } = result;
  const verdictCard = document.querySelector("#verdict-card");
  const title = document.querySelector("#verdict-title");
  const copy = document.querySelector("#verdict-copy");
  const icon = document.querySelector("#verdict-icon");
  verdictCard.dataset.tone = "caution";

  if (infinite && hasAlternative) {
    title.textContent = "Infinite regret under these inputs";
    copy.textContent = "You indicated another action is available that avoids removing an outcome. This simplified calculation still is not a full DAT v2 permissibility verdict.";
    icon.textContent = "!";
  } else if (infinite) {
    title.textContent = "Infinite regret under these inputs";
    copy.textContent = "At least one target outcome has positive probability but zero probability after the action. Whether another action avoids this result is not established by this calculation.";
    icon.textContent = "∞";
  } else {
    title.textContent = "Finite regret under these inputs";
    copy.textContent = "This is a result for the numbers and assumptions you entered, not a permission verdict. Compare alternatives and consider how uncertain your estimates are.";
    icon.textContent = "i";
  }

  document.querySelector("#score-pill").textContent = `ρ = ${format(regret)}`;
  document.querySelector("#foreclosure-value").textContent = format(foreclosure);
  document.querySelector("#baseline-value").textContent = `${format(baselineCapacity)} bits`;
  document.querySelector("#genuine-value").textContent = `${format(genuineAuthorship)} bits`;
  document.querySelector("#regret-value").textContent = format(regret);
  document.querySelector("#capture-value").textContent = `Capture JSD: ${format(capture)} bits`;
  document.querySelector("#frame-rows").replaceChildren(...frameResults.map((item, index) => {
    const row = document.createElement("tr");
    [String(index + 1), format(item.divergence), format(item.targetEntropy), format(item.foreclosure)]
      .forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      });
    return row;
  }));

  const steps = [
    `Capture: JSD(actual, disclosed) = ${format(capture)} bits.`,
    `Channel capacities: R* = ${format(baselineCapacity)} bits; raw post-action capacity = ${format(rawActionCapacity)} bits.`,
    `Genuine authorship: max(0, raw capacity - capture) = max(0, ${format(rawActionCapacity)} - ${format(capture)}) = ${format(genuineAuthorship)} bits.`,
    `Authorship deficit: R* / Rgen - 1 = ${format(authorshipDeficit)}.`,
    `Total regret: max-frame normalized foreclosure + authorship deficit = ${format(foreclosure)} + ${format(authorshipDeficit)} = ${format(regret)}.`
  ];
  document.querySelector("#calculation-steps").replaceChildren(...steps.map((text) => {
    const item = document.createElement("li");
    item.textContent = text;
    return item;
  }));
  results.hidden = false;
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  errorBox.hidden = true;
  errorBox.textContent = "";
  try {
    calculate();
  } catch (error) {
    errorBox.textContent = error.message;
    errorBox.hidden = false;
    results.hidden = true;
  }
});

function loadExample() {
  document.querySelector("#targets").value = example.targets;
  document.querySelector("#feasible").value = example.feasible;
  document.querySelector("#baseline-channel").value = example.baseline;
  document.querySelector("#action-channel").value = example.action;
  document.querySelector("#actual-frames").value = example.actual;
  document.querySelector("#revealed-frames").value = example.revealed;
  document.querySelector("#finite-alternative").checked = true;
  errorBox.hidden = true;
  calculate();
}

loadExample();

const foundationStorageKey = "dat-foundation-review-v1";
const principleStatuses = [
  ["accept", "Accept as foundational"],
  ["revise", "Revise"],
  ["reject", "Reject"],
  ["unresolved", "Unresolved"]
];
const reviewStatuses = [
  ["clear", "No issue identified in my review"],
  ["issue", "An issue remains"],
  ["", "Not reviewed"]
];
const foundationPrinciples = [
  {
    id: "equal-consideration",
    name: "Equal basic moral consideration",
    role: "Proposed foundational commitment from the existing DAT v3 section",
    exact: "Equal basic moral consideration.",
    explanation: "Each morally considerable individual receives basic consideration. This does not yet define whether equal consideration requires equal treatment in every case.",
    overlaps: "Supports O1 and P5 and the rules against sacrificing one person for many.",
    objections: "The project does not define moral considerability or explain how equal consideration works when needs, rights, or risks differ.",
    precedent: "Equal moral status and egalitarian ethical traditions.",
    cases: "Medical triage, disability and dependency, abortion, rescue, and one person versus many."
  },
  {
    id: "o1",
    name: "O1. Obligation to Respect Authorship",
    role: "Proposed foundational obligation",
    exact: "Every agent has an obligation to respect the genuine authorship of other morally considerable individuals, including their ability to form, revise, and pursue meaningful life trajectories.",
    explanation: "Protect each person's ability to shape and revise a meaningful life.",
    overlaps: "P1, P3, P4, P5, and P6 all limit ways a person's agency or standing can be overridden.",
    objections: "The project does not yet define genuine authorship, meaningful trajectories, or when respect may be limited to protect someone else.",
    precedent: "Autonomy, respect for persons, and capability-based accounts of agency.",
    cases: "Coercion, deception, medical decisions, abortion, and conflicts between a person's choices and another person's safety."
  },
  {
    id: "o2",
    name: "O2. Obligation to Prevent Serious Foreclosure",
    role: "Proposed foundational obligation",
    exact: "When an agent can reasonably prevent or substantially reduce another individual's serious and unjustified foreclosure of future possibilities, they have a presumptive obligation to do so, provided the intervention does not produce an equally or more serious unjustified foreclosure.",
    explanation: "Prevent serious, unjustified loss of future options when doing so does not cause an equal or greater such loss.",
    overlaps: "P2 and O3 address foreclosure and agency conditions. The exception overlaps with proportionality and the conflict rules.",
    objections: "The terms serious, reasonably prevent, and equally serious are not yet defined. The duty may be too demanding without limits on cost and responsibility.",
    precedent: "Duties of aid, beneficence, and capability approaches.",
    cases: "Rescue, medical triage, self-defense, abortion, and helping one person when others also need help."
  },
  {
    id: "o3",
    name: "O3. Obligation to Preserve Agency Conditions",
    role: "Proposed foundational obligation",
    exact: "Agents have an obligation not to needlessly destroy the conditions necessary for others to exercise, develop, or recover meaningful authorship.",
    explanation: "Do not needlessly remove the conditions a person needs to exercise or regain agency.",
    overlaps: "O1, P1, P4, and P5. It may also overlap with O2 when lost agency closes future options.",
    objections: "Needlessly and the conditions necessary require criteria. Duties to preserve agency can conflict with safety or with another person's agency.",
    precedent: "Autonomy, capability approaches, and duties to protect basic agency.",
    cases: "Coercion, disability and dependency, medical care, self-defense, and recovery after manipulation."
  },
  {
    id: "o4",
    name: "O4. Obligation to Repair",
    role: "Proposed foundational obligation",
    exact: "When an agent wrongfully damages another individual's authorship through coercion, manipulation, deception, or unjustified interference, they have an obligation to reasonably repair that damage where possible.",
    explanation: "Where possible, repair agency damage that one wrongfully caused.",
    overlaps: "O1 and O3 protect agency before harm. P1 and P4 identify some wrongful causes that may create a repair duty.",
    objections: "The scope of repair, responsibility over time, and duties when repair is impossible or would harm others remain open.",
    precedent: "Corrective justice, restitution, and duties to repair wrongful harm.",
    cases: "Deception, coercion, exploitation, institutional wrongdoing, and repair that conflicts with another duty."
  },
  {
    id: "o5",
    name: "O5. Obligation of Justification",
    role: "Proposed foundational obligation",
    exact: "An agent who substantially restricts another individual's meaningful authorship must be able to justify that restriction through relevant necessity, proportionality, and the absence of less restrictive alternatives.",
    explanation: "Substantial restrictions need a reasoned case for necessity, proportionality, and no less restrictive option.",
    overlaps: "P1 and P4 contain limits on restrictions. The conflict rules also call for proportionality.",
    objections: "The standard of proof, who must justify a restriction, and what counts as a valid necessity are not specified.",
    precedent: "Necessity and proportionality tests in rights, law, and political philosophy.",
    cases: "Self-defense, public safety, medical intervention, coercion, and restrictions on communication or movement."
  },
  {
    id: "p1",
    name: "P1. Prohibition of Coercive Authorship Capture",
    role: "Proposed foundational prohibition",
    exact: "It is prohibited to deliberately subordinate another individual's genuine authorship through coercion, domination, or manipulation that substantially compromises their capacity to form and revise their own commitments.",
    explanation: "Do not deliberately use coercion or manipulation to take over another person's ability to form and revise commitments.",
    overlaps: "O1, O3, O4, P4, and P6. The line between influence and capture is not defined.",
    objections: "Protective intervention can restrict choice without being domination. The test for substantial compromise needs clarification.",
    precedent: "Kantian respect for rational agency, autonomy, and accounts of undue influence.",
    cases: "Coercion, manipulation, deception, safeguarding, and emergency intervention."
  },
  {
    id: "p2",
    name: "P2. Prohibition of Unjustified Foreclosure",
    role: "Proposed foundational prohibition",
    exact: "It is prohibited to impose severe, avoidable, and unjustified foreclosure upon another individual's meaningful future possibilities.",
    explanation: "Do not unjustifiably impose severe and avoidable loss of meaningful future options.",
    overlaps: "O2 directly addresses prevention of foreclosure. P4 and O3 address destruction of agency.",
    objections: "Severe, avoidable, and meaningful need shared criteria. Not every lost option is wrongful.",
    precedent: "Rights-based limits, harm prevention, and capability approaches.",
    cases: "Medical triage, rescue, self-defense, abortion, and decisions that close another person's life options."
  },
  {
    id: "p3",
    name: "P3. Prohibition of Instrumental Elimination",
    role: "Proposed foundational prohibition",
    exact: "It is prohibited to treat another morally considerable individual as merely an instrument for maximizing someone else's authorship or future possibilities.",
    explanation: "Do not erase a person's standing and use them only as a tool for another person's benefit.",
    overlaps: "P6 draws on Kant's prohibition against treating humanity merely as a means. Equal consideration and the conflict rules are also relevant.",
    objections: "The project needs a test for treating someone merely as a means, especially when people cooperate or impose justified burdens.",
    precedent: "Kant's Formula of Humanity and rights-based protections against using people merely as tools.",
    cases: "Medical triage, rescue, research consent, coercion, and sacrificing one person to save many."
  },
  {
    id: "p4",
    name: "P4. Prohibition of Deliberate Agency Destruction",
    role: "Proposed foundational prohibition with a stated necessity condition",
    exact: "It is prohibited to deliberately destroy another individual's capacity for meaningful authorship when that destruction is not justified by a sufficiently serious competing necessity.",
    explanation: "Do not deliberately destroy another person's agency unless a sufficiently serious competing necessity justifies it.",
    overlaps: "O3, P1, P2, and P6. The exception depends on the justification rules in O5.",
    objections: "Sufficiently serious competing necessity is open to interpretation and could become an overly broad exception.",
    precedent: "Autonomy rights, necessity defenses, and limits on intentional harm.",
    cases: "Self-defense, medical treatment, coercion, rescue, and protection from imminent harm."
  },
  {
    id: "p5",
    name: "P5. Prohibition of Arbitrary Exclusion",
    role: "Proposed foundational prohibition",
    exact: "It is prohibited to exclude an individual from moral consideration merely because they possess less present decision-making capacity, cannot communicate their preferences, or depend upon others.",
    explanation: "A person's current capacity, communication, or dependence alone is not a reason to ignore their moral standing.",
    overlaps: "Equal basic moral consideration, O1, P3, and P6. It is especially relevant when authorship is developing or cannot be expressed.",
    objections: "The principle protects consideration but does not say how to represent interests when preferences cannot be communicated.",
    precedent: "Equal moral status, disability ethics, and protections for people with limited or changing capacity.",
    cases: "Disability, infancy, unconsciousness, dementia, medical triage, and fetal moral standing."
  },
  {
    id: "p6",
    name: "P6. Principle of Humanity (Kant)",
    role: "Proposed foundational prohibition and interpretive principle",
    exact: "Act so that you treat humanity, whether in your own person or in the person of another, always at the same time as an end, never merely as a means.",
    explanation: "People must be respected as ends in themselves, not merely used as instruments. Cooperation and using another person as a means are not automatically wrong. The concern is treating someone merely as a means. Deception, coercion, exploitation, or bypassing rational agency may violate the principle. It applies to oneself and to others.",
    overlaps: "P3 is a close DAT-specific statement of the ban on treating another person merely as an instrument. P1 and O1 also protect rational agency.",
    objections: "The meaning and application of humanity, rational agency, and merely as a means are debated. This principle does not settle who has moral standing.",
    precedent: "Kant's Formula of Humanity in the Groundwork of the Metaphysics of Morals.",
    cases: "Deception, coercion, cooperation, exploitation, self-regarding choices, abortion, and fetal moral standing.",
    note: "Whether Kant's concept of humanity includes or excludes fetuses is left open. This page does not use P6 to reach a pro-choice or pro-life conclusion."
  },
  {
    id: "c1",
    name: "Conflict rule 1. No automatic priority",
    role: "Proposed supporting rule for conflicts",
    exact: "No individual's authorship automatically overrides everyone else's.",
    explanation: "One person's authorship matters, but it does not settle a conflict by itself.",
    overlaps: "Equal basic moral consideration and the rules about numbers and proportionality.",
    objections: "The rule denies automatic priority but does not supply a complete method for deciding who should prevail.",
    precedent: "Pluralist accounts of rights and equal moral status.",
    cases: "Self-defense, medical triage, rescue, and conflicting obligations."
  },
  {
    id: "c2",
    name: "Conflict rule 2. Numbers are not automatically decisive",
    role: "Proposed supporting rule for conflicts",
    exact: "Greater numbers of beneficiaries do not automatically justify sacrificing an individual.",
    explanation: "A larger number affected is relevant information, but does not by itself permit sacrificing one person.",
    overlaps: "P3 and equal moral consideration. It may constrain aggregate minimax or leximin comparisons.",
    objections: "The rule needs to distinguish using a person merely as a means from unavoidable harm during rescue or triage.",
    precedent: "Deontological limits on aggregation and rights-based constraints.",
    cases: "Medical triage, rescue, sacrificing one person to save many, and public health."
  },
  {
    id: "c3",
    name: "Conflict rule 3. Proportional restrictions",
    role: "Proposed supporting rule for conflicts",
    exact: "Restrictions must be proportionate to the competing threat or obligation.",
    explanation: "A restriction should not be greater than needed for the competing reason.",
    overlaps: "O5 and P4. It is a central test for exceptions to prohibitions.",
    objections: "The project does not define how to compare unlike harms or who decides what is proportionate.",
    precedent: "Proportionality tests in rights theory, law, and public ethics.",
    cases: "Self-defense, rescue, medical intervention, coercion, and emergency restrictions."
  },
  {
    id: "c4",
    name: "Conflict rule 4. Minimize serious unjustified violations",
    role: "Proposed supporting rule for conflicts",
    exact: "When multiple obligations conflict, choose the feasible action that minimizes the most serious unjustified authorship violations.",
    explanation: "When duties cannot all be met, first compare the seriousness of unjustified violations, not only total benefit.",
    overlaps: "O2, P2, P3, and DAT's proposed worst-first minimax and leximin comparison.",
    objections: "This rule needs a way to compare seriousness without arbitrary scoring. Some conflicts may have no feasible option that avoids violation.",
    precedent: "Threshold deontology and priority rules in pluralist moral theories.",
    cases: "Medical triage, rescue, self-defense, and one person's claim versus many."
  }
];
const consistencyQuestions = [
  {
    id: "logic",
    title: "Logical consistency",
    prompt: "Can any obligations and prohibitions require conflicting actions in the same case? Are exceptions stated clearly?",
    concern: "O2 may require intervention while P3 or P4 may prohibit an intervention that treats someone merely as a means or destroys agency."
  },
  {
    id: "redundancy",
    title: "Redundancy",
    prompt: "Does each principle add a distinct reason, or is it already covered by another principle?",
    concern: "O1, O3, P1, P3, P4, and P6 overlap around respect for agency and persons. P3 and P6 may express closely related limits."
  },
  {
    id: "completeness",
    title: "Completeness",
    prompt: "What important situations remain unexplained by the proposed principles?",
    concern: "The list does not yet give rules for property, privacy, fair distribution, responsibility, environmental duties, or conflicts with institutions."
  },
  {
    id: "originality",
    title: "Originality and precedent",
    prompt: "Which principles have established philosophical precedents, and what is distinctive about DAT's formulation?",
    concern: "P6 is explicitly Kantian. Other principles overlap with autonomy, duties of aid, corrective justice, equality, rights, and proportionality. A source-based literature review has not been completed."
  },
  {
    id: "applicability",
    title: "Applicability",
    prompt: "Can the principles be applied consistently to abortion, self-defense, medical triage, coercion, deception, rescue, and conflicting duties?",
    concern: "These cases are listed as tests, not solved examples. Fetal moral standing is explicitly left open."
  },
  {
    id: "neutrality",
    title: "Neutrality",
    prompt: "Do conclusions follow from stated principles and facts, rather than from a conclusion selected in advance?",
    concern: "Terms such as meaningful, serious, unjustified, necessity, and moral considerability can hide prior judgments unless defined and applied consistently."
  },
  {
    id: "mathematics",
    title: "Mathematical compatibility",
    prompt: "Can the principles be represented in DAT without arbitrary scores or unjustified weights?",
    concern: "Categorical prohibitions, exceptions, duties, and uncertain facts do not yet have a validated formal representation in the DAT v2 regret calculator."
  }
];
const continuingQuestions = [
  "The conditions for moral considerability and equal basic consideration have not been fully defined.",
  "Terms such as serious, meaningful, unjustified, necessity, and proportionality need public criteria.",
  "The P6 question of fetal moral standing remains open. No conclusion is selected here.",
  "The proposed principles and their relationship to DAT's mathematical procedure have not received an independent consistency review."
];

const foundationPrincipleList = document.querySelector("#foundation-principles");
const foundationChecks = document.querySelector("#foundation-checks");
const foundationError = document.querySelector("#foundation-error");
const foundationConfirmation = document.querySelector("#foundation-confirmation");
const foundationFinalized = document.querySelector("#foundation-finalized");
const foundationApproval = document.querySelector("#foundation-approval");
const foundationSaveStatus = document.querySelector("#foundation-save-status");
let foundationState = {
  decisions: {},
  checks: {},
  finalizedAt: null
};
let foundationReviewFingerprint = "";

function makeElement(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function makeList(items) {
  const list = makeElement("ul");
  items.forEach((text) => list.append(makeElement("li", "", text)));
  return list;
}

function renderFoundationPrinciples() {
  foundationPrincipleList.replaceChildren(...foundationPrinciples.map((principle) => {
    const card = makeElement("article", "foundation-principle");
    card.dataset.principleId = principle.id;
    card.append(makeElement("h4", "", principle.name));
    card.append(makeElement("p", "principle-role", principle.role));
    card.append(makeElement("p", "principle-label", "Exact wording"));
    card.append(makeElement("blockquote", "principle-wording", principle.exact));
    card.append(makeElement("p", "principle-label", "Explanation"));
    card.append(makeElement("p", "", principle.explanation));
    if (principle.note) card.append(makeElement("p", "principle-note", principle.note));
    card.append(makeElement("p", "principle-label", "Overlap with other principles"));
    card.append(makeElement("p", "", principle.overlaps));
    card.append(makeElement("p", "principle-label", "Potential contradictions or objections"));
    card.append(makeElement("p", "", principle.objections));
    card.append(makeElement("p", "principle-label", "Philosophical precedent"));
    card.append(makeElement("p", "", principle.precedent));
    card.append(makeElement("p", "principle-label", "Cases that test it"));
    card.append(makeElement("p", "", principle.cases));

    const statusLabel = makeElement("label", "foundation-status-label", "Your decision");
    const status = makeElement("select", "foundation-status");
    status.id = `foundation-status-${principle.id}`;
    status.dataset.principleId = principle.id;
    statusLabel.htmlFor = status.id;
    status.append(new Option("Choose a decision", ""));
    principleStatuses.forEach(([value, label]) => status.append(new Option(label, value)));
    status.value = foundationState.decisions[principle.id]?.status ?? "";
    card.append(statusLabel, status);

    const notesLabel = makeElement("label", "foundation-notes-label", "Revision notes or unresolved concerns");
    const notes = makeElement("textarea", "foundation-notes");
    notes.id = `foundation-notes-${principle.id}`;
    notes.dataset.principleId = principle.id;
    notes.rows = 2;
    notes.value = foundationState.decisions[principle.id]?.notes ?? "";
    notesLabel.htmlFor = notes.id;
    card.append(notesLabel, notes);
    return card;
  }));
}

function renderConsistencyQuestions() {
  foundationChecks.replaceChildren(...consistencyQuestions.map((question) => {
    const card = makeElement("fieldset", "foundation-check");
    card.append(makeElement("legend", "", question.title));
    card.append(makeElement("p", "", question.prompt));
    card.append(makeElement("p", "known-concern", `Known question: ${question.concern}`));

    const label = makeElement("label", "foundation-status-label", "Your review");
    const select = makeElement("select", "foundation-check-status");
    select.id = `foundation-check-${question.id}`;
    select.dataset.checkId = question.id;
    label.htmlFor = select.id;
    reviewStatuses.forEach(([value, text]) => select.append(new Option(text, value)));
    select.value = foundationState.checks[question.id]?.status ?? "";
    card.append(label, select);

    const noteLabel = makeElement("label", "foundation-notes-label", "Reason or open issue");
    const note = makeElement("textarea", "foundation-check-notes");
    note.id = `foundation-check-notes-${question.id}`;
    note.dataset.checkId = question.id;
    note.rows = 2;
    note.value = foundationState.checks[question.id]?.notes ?? "";
    noteLabel.htmlFor = note.id;
    card.append(noteLabel, note);
    return card;
  }));
}

function readFoundationForm() {
  const decisions = {};
  foundationPrinciples.forEach((principle) => {
    const status = document.querySelector(`#foundation-status-${principle.id}`).value;
    const notes = document.querySelector(`#foundation-notes-${principle.id}`).value.trim();
    if (!status) throw new Error(`Choose a decision for ${principle.name}.`);
    if (status === "revise" && !notes) throw new Error(`Add revision notes for ${principle.name}.`);
    decisions[principle.id] = { status, notes };
  });

  const checks = {};
  consistencyQuestions.forEach((question) => {
    const status = document.querySelector(`#foundation-check-${question.id}`).value;
    const notes = document.querySelector(`#foundation-check-notes-${question.id}`).value.trim();
    if (!status) throw new Error(`Complete the ${question.title.toLowerCase()} review.`);
    if (!reviewStatuses.some(([value]) => value === status && value !== "")) {
      throw new Error(`Choose a valid review result for ${question.title.toLowerCase()}.`);
    }
    if (!notes) throw new Error(`Add a reason or open issue for ${question.title.toLowerCase()}.`);
    checks[question.id] = { status, notes };
  });
  return { decisions, checks };
}

function saveFoundationState() {
  try {
    localStorage.setItem(foundationStorageKey, JSON.stringify(foundationState));
    foundationSaveStatus.textContent = "Your review is saved in this browser only.";
    return true;
  } catch (error) {
    foundationSaveStatus.textContent = `The browser could not save this review: ${error.message}`;
    return false;
  }
}

function loadFoundationState() {
  try {
    const stored = localStorage.getItem(foundationStorageKey);
    if (!stored) return;
    const parsed = JSON.parse(stored);
    if (!parsed
      || typeof parsed !== "object"
      || !parsed.decisions
      || typeof parsed.decisions !== "object"
      || Array.isArray(parsed.decisions)
      || !parsed.checks
      || typeof parsed.checks !== "object"
      || Array.isArray(parsed.checks)) {
      throw new Error("The saved review has an unexpected format.");
    }
    const finalizedAt = typeof parsed.finalizedAt === "string" && Number.isFinite(Date.parse(parsed.finalizedAt))
      ? parsed.finalizedAt
      : null;
    foundationState = {
      decisions: parsed.decisions,
      checks: parsed.checks,
      finalizedAt
    };
  } catch (error) {
    foundationSaveStatus.textContent = `A saved review could not be loaded: ${error.message}. Your current page review starts blank.`;
  }
}

function getPrincipleStatusLabel(status) {
  return principleStatuses.find(([value]) => value === status)?.[1] ?? "Not selected";
}

function buildFoundationReview(form) {
  const selectedItems = document.querySelector("#foundation-selected-items");
  const unresolvedItems = document.querySelector("#foundation-unresolved-items");
  const noUnresolved = document.querySelector("#no-unresolved-issues");
  selectedItems.replaceChildren();
  const unresolved = [];
  const principleRecords = foundationPrinciples.map((principle) => {
    const decision = form.decisions[principle.id];
    const item = makeElement("article", "review-principle");
    item.append(makeElement("h5", "", `${principle.name}: ${getPrincipleStatusLabel(decision.status)}`));
    item.append(makeElement("p", "principle-role", principle.role));
    item.append(makeElement("p", "principle-label", "Exact wording"));
    item.append(makeElement("blockquote", "principle-wording", principle.exact));
    item.append(makeElement("p", "principle-label", "Explanation"));
    item.append(makeElement("p", "", principle.explanation));
    item.append(makeElement("p", "principle-label", "Overlap"));
    item.append(makeElement("p", "", principle.overlaps));
    item.append(makeElement("p", "principle-label", "Potential objections"));
    item.append(makeElement("p", "", principle.objections));
    item.append(makeElement("p", "principle-label", "Philosophical precedent"));
    item.append(makeElement("p", "", principle.precedent));
    item.append(makeElement("p", "principle-label", "Test cases"));
    item.append(makeElement("p", "", principle.cases));
    if (principle.note) item.append(makeElement("p", "principle-note", principle.note));
    item.append(makeElement("p", "decision-note", `Review note: ${decision.notes || "No additional note entered."}`));
    selectedItems.append(item);

    unresolved.push(`Potential objection to ${principle.name}, not treated as resolved by its decision: ${principle.objections}`);
    if (decision.status === "revise" || decision.status === "unresolved") {
      const description = decision.notes || principle.objections;
      unresolved.push(`${principle.name}: ${description}`);
    }
    return { id: principle.id, status: decision.status, notes: decision.notes };
  });

  consistencyQuestions.forEach((question) => {
    const review = form.checks[question.id];
    if (review.status === "issue") {
      unresolved.push(`${question.title}: ${review.notes}`);
    } else {
      selectedItems.append(makeElement("p", "review-check", `${question.title}: No issue identified in this review. Note: ${review.notes}`));
    }
  });

  continuingQuestions.forEach((question) => unresolved.push(question));
  unresolvedItems.replaceChildren(...unresolved.map((text) => makeElement("li", "", text)));
  noUnresolved.hidden = unresolved.length > 0;
  return {
    decisions: principleRecords,
    checks: consistencyQuestions.map((question) => ({
      id: question.id,
      status: form.checks[question.id].status,
      notes: form.checks[question.id].notes
    })),
    unresolved
  };
}

function invalidateFoundationReview() {
  foundationConfirmation.hidden = true;
  foundationApproval.checked = false;
  foundationReviewFingerprint = "";
  foundationError.hidden = true;
  if (!foundationState.finalizedAt) foundationSaveStatus.textContent = "Review changed. Save and review the updated foundation before finalizing.";
}

function updateFoundationLock() {
  const locked = Boolean(foundationState.finalizedAt);
  foundationPrincipleList.querySelectorAll("select, textarea").forEach((input) => { input.disabled = locked; });
  foundationChecks.querySelectorAll("select, textarea").forEach((input) => { input.disabled = locked; });
  document.querySelector("#review-foundation").hidden = locked;
  foundationConfirmation.hidden = true;
  foundationFinalized.hidden = !locked;
  if (locked) {
    const date = new Date(foundationState.finalizedAt);
    document.querySelector("#foundation-finalized-copy").textContent =
      `This version was marked finalized in this browser on ${date.toLocaleString()}. It includes the unresolved issues recorded above. This is not a claim that the theory is complete or universally accepted.`;
  }
}

loadFoundationState();
renderFoundationPrinciples();
renderConsistencyQuestions();
updateFoundationLock();

foundationPrincipleList.addEventListener("input", invalidateFoundationReview);
foundationChecks.addEventListener("input", invalidateFoundationReview);
foundationPrincipleList.addEventListener("change", invalidateFoundationReview);
foundationChecks.addEventListener("change", invalidateFoundationReview);

document.querySelector("#review-foundation").addEventListener("click", () => {
  foundationError.hidden = true;
  document.querySelector("#foundation-selected-items").replaceChildren();
  try {
    const form = readFoundationForm();
    foundationState.decisions = form.decisions;
    foundationState.checks = form.checks;
    if (!saveFoundationState()) throw new Error("Resolve the browser storage problem before finalizing.");
    const review = buildFoundationReview(form);
    foundationReviewFingerprint = JSON.stringify(review);
    foundationConfirmation.hidden = false;
    foundationApproval.checked = false;
  } catch (error) {
    foundationError.textContent = error.message;
    foundationError.hidden = false;
  }
});

document.querySelector("#finalize-foundations").addEventListener("click", () => {
  foundationError.hidden = true;
  try {
    if (!foundationApproval.checked) throw new Error("Check the approval box after reviewing the foundation and open issues.");
    const form = readFoundationForm();
    const review = buildFoundationReview(form);
    if (JSON.stringify(review) !== foundationReviewFingerprint) {
      foundationConfirmation.hidden = true;
      throw new Error("The review changed. Review the current foundation and issues again before finalizing.");
    }
    foundationState.decisions = form.decisions;
    foundationState.checks = form.checks;
    foundationState.finalizedAt = new Date().toISOString();
    if (!saveFoundationState()) {
      foundationState.finalizedAt = null;
      throw new Error("Finalization was not saved. Fix the browser storage problem and try again.");
    }
    foundationApproval.checked = false;
    updateFoundationLock();
  } catch (error) {
    foundationError.textContent = error.message;
    foundationError.hidden = false;
  }
});

document.querySelector("#reopen-foundation").addEventListener("click", () => {
  foundationState.finalizedAt = null;
  if (!saveFoundationState()) {
    foundationState.finalizedAt = new Date().toISOString();
    updateFoundationLock();
    foundationError.textContent = "The review could not be reopened because the browser could not update its saved state.";
    foundationError.hidden = false;
    return;
  }
  updateFoundationLock();
  foundationSaveStatus.textContent = "Review reopened. Update the decisions and complete a new review before finalizing again.";
});
