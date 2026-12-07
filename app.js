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

const sensForm = document.querySelector("#sens-form");
const sensError = document.querySelector("#sens-error");
const sensResults = document.querySelector("#sens-results");
const sensActions = document.querySelector("#sens-actions");
const sensActionTemplate = document.querySelector("#sens-action-template");
let sensActionCount = 0;

function addSensAction() {
  sensActionCount += 1;
  const index = sensActionCount;
  const card = sensActionTemplate.content.firstElementChild.cloneNode(true);
  card.dataset.actionIndex = String(index);
  card.querySelector("legend").textContent = `Action ${index}`;
  card.querySelectorAll("[id]").forEach((item) => {
    item.id = `${item.id}-${index}`;
  });
  card.querySelectorAll("label[for]").forEach((label) => {
    label.htmlFor = `${label.htmlFor}-${index}`;
  });
  card.querySelector(".sens-remove-action").setAttribute("aria-label", `Remove action ${index}`);
  sensActions.append(card);
}

function readSensNumber(input, label, options = {}) {
  const raw = input.value.trim();
  if (!raw) throw new Error(`${label} is required.`);
  const value = Number(raw);
  if (!Number.isFinite(value)) throw new Error(`${label} must be a finite number.`);
  if (options.positive && value <= 0) throw new Error(`${label} must be greater than 0.`);
  if (options.min !== undefined && value < options.min) {
    throw new Error(`${label} must be at least ${options.min}.`);
  }
  if (options.max !== undefined && value > options.max) {
    throw new Error(`${label} must be no more than ${options.max}.`);
  }
  return value;
}

function readSensAction(card) {
  const field = (name) => card.querySelector(`[data-field="${name}"]`);
  const name = field("name").value.trim();
  if (!name) throw new Error("Every action needs a name.");

  const action = {
    name,
    deltaF: readSensNumber(field("deltaF"), `${name}: ΔF`),
    irr: readSensNumber(field("irr"), `${name}: irreversibility`, { min: 0 }),
    ante: readSensNumber(field("ante"), `${name}: anticipatory volume`),
    glue: readSensNumber(field("glue"), `${name}: gluability`, { min: 0 }),
    expansion: readSensNumber(field("expansion"), `${name}: spectral expansion`, { min: 0 }),
    normLoss: readSensNumber(field("normLoss"), `${name}: norm loss`, { min: 0, max: 1 }),
    symmetry: field("symmetry").checked,
    charges: field("charges").checked
  };
  return action;
}

function calculateSens() {
  const weights = {
    alpha: readSensNumber(document.querySelector("#sens-alpha"), "α", { positive: true }),
    beta: readSensNumber(document.querySelector("#sens-beta"), "β", { positive: true }),
    eta: readSensNumber(document.querySelector("#sens-eta"), "η", { positive: true }),
    zeta: readSensNumber(document.querySelector("#sens-zeta"), "ζ", { positive: true }),
    nu: readSensNumber(document.querySelector("#sens-nu"), "ν", { positive: true })
  };
  const threshold = readSensNumber(document.querySelector("#sens-theta"), "θ");
  const tolerance = readSensNumber(document.querySelector("#sens-epsilon"), "εcomp", { min: 0 });
  const stabilityLimit = readSensNumber(document.querySelector("#sens-rho"), "ρ", { min: 0 });
  const cards = [...sensActions.querySelectorAll(".sens-action-card")];
  if (cards.length < 2) throw new Error("Enter at least two actions to compare.");
  const actions = cards.map(readSensAction);
  const names = actions.map((action) => action.name.toLocaleLowerCase());
  if (new Set(names).size !== names.length) throw new Error("Give each action a different name.");

  actions.forEach((action) => {
    action.score = -action.deltaF
      - weights.beta * action.irr
      + weights.alpha * action.ante
      - weights.eta * action.glue
      - weights.zeta * action.expansion
      - weights.nu * action.normLoss;
    if (!Number.isFinite(action.score)) {
      throw new Error(`${action.name}: score overflowed; use smaller values or weights.`);
    }
    action.filterFailures = [];
    if (!action.symmetry) action.filterFailures.push("symmetry invariance not checked");
    if (!action.charges) action.filterFailures.push("charge conservation not checked");
    if (action.expansion > stabilityLimit) action.filterFailures.push("spectral limit exceeded");
    action.admissible = action.filterFailures.length === 0;
  });

  renderSens(actions, weights, threshold, tolerance);
}

function renderSens(actions, weights, threshold, tolerance) {
  const eligible = actions.filter((action) => action.admissible).sort((a, b) => b.score - a.score);
  const summary = document.querySelector("#sens-summary");
  if (eligible.length === 0) {
    summary.textContent = "No action passes all the hard filters you marked. Recheck the evidence and thresholds; this tool cannot determine whether a filter was correctly assessed.";
  } else {
    const leader = eligible[0];
    const passesThreshold = leader.score >= threshold;
    if (eligible.length === 1) {
      summary.textContent = `${leader.name} is the only action that passes the stated filters. Its score is ${leader.score.toFixed(4)} and it ${passesThreshold ? "meets" : "does not meet"} your θ threshold.`;
    } else {
      const gap = leader.score - eligible[1].score;
      const close = gap <= tolerance;
      summary.textContent = close
        ? `${leader.name} has the highest numeric score, but its lead (${gap.toFixed(4)}) is within εcomp (${tolerance.toFixed(4)}); treat the ranking as unresolved in practice. The top score ${passesThreshold ? "meets" : "does not meet"} your θ threshold.`
        : `${leader.name} is the unique highest-scoring action under the entered estimates. Its lead (${gap.toFixed(4)}) exceeds εcomp (${tolerance.toFixed(4)}), and the top score ${passesThreshold ? "meets" : "does not meet"} your θ threshold.`;
    }
  }

  const rows = [...actions]
    .sort((a, b) => b.score - a.score)
    .map((action) => {
      const row = document.createElement("tr");
      const filterResult = action.admissible
        ? "Pass"
        : `Excluded: ${action.filterFailures.join("; ")}`;
      const thresholdResult = action.admissible
        ? action.score >= threshold ? "Meets θ" : "Below θ"
        : "Not assessed";
      const scoreWork = `−(${action.deltaF}) − ${weights.beta}×${action.irr} + ${weights.alpha}×${action.ante} − ${weights.eta}×${action.glue} − ${weights.zeta}×${action.expansion} − ${weights.nu}×${action.normLoss}`;
      [action.name, filterResult, action.score.toFixed(4), thresholdResult, scoreWork].forEach((value) => {
        const cell = document.createElement("td");
        cell.textContent = value;
        row.append(cell);
      });
      return row;
    });
  document.querySelector("#sens-result-rows").replaceChildren(...rows);
  sensResults.hidden = false;
}

addSensAction();
addSensAction();

document.querySelector("#sens-add-action").addEventListener("click", addSensAction);
sensActions.addEventListener("click", (event) => {
  const removeButton = event.target.closest(".sens-remove-action");
  if (!removeButton) return;
  if (sensActions.querySelectorAll(".sens-action-card").length <= 2) {
    sensError.textContent = "Keep at least two actions for a comparison.";
    sensError.hidden = false;
    return;
  }
  removeButton.closest(".sens-action-card").remove();
  sensError.hidden = true;
});

sensForm.addEventListener("submit", (event) => {
  event.preventDefault();
  sensError.hidden = true;
  sensError.textContent = "";
  try {
    calculateSens();
  } catch (error) {
    sensError.textContent = error.message;
    sensError.hidden = false;
    sensResults.hidden = true;
  }
});
