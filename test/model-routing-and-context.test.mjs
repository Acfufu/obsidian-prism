import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { createRequire } from 'node:module';

import { TrajectoryJson } from '../vendor/pulse-dashboard/sidecars/panel/trajectory-json.mjs';
import {
  buildRendererRpcExpression,
  normalizeRendererUserStatus,
  normalizeRendererTrajectory,
  extractModelLabelMap,
  extractModelEnums,
} from '../vendor/pulse-dashboard/sidecars/panel/renderer-rpc-adapter.mjs';
import {
  canonicalModelBase,
  detectRouteMismatch,
  trajectoryMetrics,
} from '../vendor/pulse-dashboard/sidecars/panel/metrics.mjs';
import { contextMetrics, modelContextCapacity, safeContext } from '../vendor/pulse-dashboard/sidecars/panel/context.mjs';
import { safeMetrics, reconcileMetrics } from '../vendor/pulse-dashboard/sidecars/panel/history.mjs';
import { MetricsStore } from '../vendor/pulse-dashboard/sidecars/panel/store.mjs';
import { usageRecords } from '../vendor/pulse-dashboard/sidecars/panel/usage.mjs';
import { DiskStatistics } from '../vendor/pulse-dashboard/sidecars/panel/disk-statistics.mjs';
import { buildMetricsBindingReply } from '../src/daemon/metrics-delta.mjs';

const require = createRequire(import.meta.url);
const usageCore = require('../usage-core.js');
const CID = '12345678-1234-4123-8123-123456789abc';

test('S109-2: canonicalModelBase & zero-false-positive detectRouteMismatch across variants and cross-routes', () => {
  assert.equal(canonicalModelBase('Gemini 4 Neon (Default)'), 'gemini 4 neon');
  assert.equal(canonicalModelBase('Claude Sonnet 4.6 (Thinking)'), 'claude sonnet 4 6');
  assert.equal(canonicalModelBase('claude-opus-4-6-thinking'), 'claude opus 4 6');

  // Zero false positives on same model variants / Auto / missing / opaque IDs
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Neon (High)', routedModel: 'gemini-4-neon-xhigh' }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (Default)', routedModel: 'gemini-4-carbon-thinking' }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Claude Sonnet 4.6 (Thinking)', routedModel: 'claude-sonnet-4-6-20250514' }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Claude Opus 4.6 (Thinking) [200K]', routedModel: 'MODEL_PLACEHOLDER_M26' }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Auto', routedModel: 'claude-sonnet-4-6' }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Neon (High)', routedModel: null }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Neon (High)', routedModel: '1427' }), false);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Neon (High)', routedModel: 'opaque-internal-v2' }), false);

  // Genuine cross-family, gray-test suffixes, non-public enum & explicit flag mismatches return true
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Neon (High)', routedModel: 'claude-sonnet-4-6' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Claude Sonnet 4.6', routedModel: 'gemini-3.8-flash' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (High)', routedModel: 'gemini-3.8-flash' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (High)', routedModel: 'gemini-4-carbon-tiered' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (High)', routedModel: 'gemini-4-carbon-canary' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (High)', routedModel: 'gemini-4-carbon-exp' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (High)', routedModel: 'gemini-4-carbon-preview' }), true);
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Carbon (High)', routedModel: 'gemini-4-carbon-ab' }), true);
  assert.equal(
    detectRouteMismatch({
      selectedModel: 'Gemini 4 Carbon (High)',
      routedModel: 'gemini-4-carbon',
      modelEnum: 'MODEL_PLACEHOLDER_M530',
      knownModelEnums: new Map([['1035', 'MODEL_GEMINI_4_CARBON_HIGH']]),
    }),
    true
  );
  assert.equal(
    detectRouteMismatch({
      selectedModel: 'Gemini 4 Carbon (High)',
      routedModel: 'gemini-4-carbon',
      modelEnum: 'MODEL_GEMINI_4_CARBON_HIGH',
      knownModelEnums: new Map([['1035', 'MODEL_GEMINI_4_CARBON_HIGH']]),
    }),
    false
  );
  assert.equal(detectRouteMismatch({ selectedModel: 'Gemini 4 Neon (High)', routedModel: '', customMetadata: { used_claude: 'true' } }), true);
});

test('S109-2: TrajectoryJson, RPC adapter, normalizers, MetricsStore, metrics-delta & usage ledger dual-track passthrough', async (t) => {
  // 1) TrajectoryJson retains responseModelFull + customMetadata scalars and drops prompt-like custom keys
  const proj = new TrajectoryJson();
  proj.write(JSON.stringify({
    trajectory: {
      cascadeId: CID,
      steps: [{ type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', metadata: { createdAt: { seconds: 1000, nanos: 0 } } }],
      generatorMetadata: [{
        stepIndices: [0],
        chatModel: {
          model: 1035,
          responseModel: 'claude-sonnet-4-6',
          responseModelFull: 'claude-sonnet-4-6-20250514',
          customMetadata: { used_claude: 'true', used_non_gemini_model: 'true', model_enum: 'MODEL_PLACEHOLDER_M35', secretPrompt: 'DROP' },
          usage: { inputTokens: '2000', outputTokens: '300', cacheReadTokens: '18000', apiProvider: 26, responseId: 'r1' },
        },
      }],
    },
  }));
  const projected = proj.end();
  const pChat = projected.trajectory.generatorMetadata[0].chatModel;
  assert.equal(pChat.responseModelFull, 'claude-sonnet-4-6-20250514');
  assert.equal(pChat.customMetadata.model_enum, 'MODEL_PLACEHOLDER_M35');
  assert.equal(pChat.customMetadata.secretPrompt, undefined);

  // 2) Renderer RPC GetUserStatus accepts modelOrAlias.model flat shape & extractModelEnums works
  const fakeUserStatusRaw = {
    userStatus: {
      email: 'dev@example.com',
      cascadeModelConfigData: {
        clientModelConfigs: [
          { label: 'Gemini 4 Neon (High)', modelId: 'MODEL_GEMINI_4_NEON_HIGH', modelOrAlias: { model: 1035 } },
        ],
      },
    },
  };
  const rpcSb = {
    Date, Math, Number, String, Boolean, Array, Object, Map, Set, WeakRef, JSON, RegExp, Promise,
    document: {
      getElementById: () => ({
        __reactContainer$test: {
          memoizedProps: {
            value: {
              getUserStatus: async () => fakeUserStatusRaw,
              getCascadeTrajectory: async () => projected,
            },
          },
          child: null,
          sibling: null,
        },
      }),
    },
    location: { href: 'http://localhost/' },
  };
  rpcSb.globalThis = rpcSb;
  rpcSb.window = rpcSb;

  const userRes = await vm.runInNewContext(buildRendererRpcExpression('GetUserStatus', {}), rpcSb);
  assert.equal(userRes.ok, true);
  const normUser = normalizeRendererUserStatus(userRes.data);
  const labelMap = extractModelLabelMap(normUser);
  const enumMap = extractModelEnums(normUser);
  assert.equal(labelMap.get('1035'), 'Gemini 4 Neon (High)');
  assert.equal(enumMap.get('1035'), 'MODEL_GEMINI_4_NEON_HIGH');

  const trajRpc = await vm.runInNewContext(buildRendererRpcExpression('GetCascadeTrajectory', { cascadeId: CID }), rpcSb);
  assert.equal(trajRpc.ok, true);
  const normTraj = normalizeRendererTrajectory(trajRpc.data, CID, labelMap);
  const normChat = normTraj.trajectory.generatorMetadata[0].chatModel;
  // modelDisplayName must NOT be synthesized from labelMap; selectedModel carries labelMap selection
  assert.equal(normChat.modelDisplayName, undefined);
  assert.equal(normChat.selectedModel, 'Gemini 4 Neon (High)');
  assert.equal(normChat.responseModelFull, 'claude-sonnet-4-6-20250514');
  assert.equal(normChat.customMetadata.model_enum, 'MODEL_PLACEHOLDER_M35');

  // 3) trajectoryMetrics computes routedModel, selectedModel, modelEnum, routeMismatch, cache rates & safeContext parity
  const met = trajectoryMetrics(normTraj, null, { knownModelEnums: enumMap, knownModelLabels: labelMap });
  assert.equal(met.routedModel, 'claude-sonnet-4-6-20250514');
  assert.equal(met.selectedModel, 'Gemini 4 Neon (High)');
  assert.equal(met.modelEnum, 'MODEL_PLACEHOLDER_M35');
  assert.equal(met.routeMismatch, true);
  assert.equal(met.model, 'Claude Sonnet 4.6');
  assert.equal(met.latestCacheRate, 0.9);
  assert.equal(met.avgCacheRate, 0.9);
  assert.equal(modelContextCapacity(met.context.model), 1000000);
  assert.equal(met.context.routedModel, 'claude-sonnet-4-6-20250514');
  assert.equal(met.context.selectedModel, 'Gemini 4 Neon (High)');
  assert.equal(met.context.modelEnum, 'MODEL_PLACEHOLDER_M35');
  assert.equal(met.context.routeMismatch, true);
  assert.deepEqual(safeContext(met.context), met.context);

  const safeHist = safeMetrics(met, CID);
  assert.equal(safeHist.routedModel, 'claude-sonnet-4-6-20250514');
  assert.equal(safeHist.selectedModel, 'Gemini 4 Neon (High)');
  assert.equal(safeHist.modelEnum, 'MODEL_PLACEHOLDER_M35');
  assert.equal(safeHist.routeMismatch, true);
  assert.equal(safeHist.latestCacheRate, 0.9);
  assert.equal(safeHist.avgCacheRate, 0.9);
  assert.equal(reconcileMetrics(null, met).routedModel, 'claude-sonnet-4-6-20250514');

  // 4) Opaque internal routedModel falls back to selectedModel for capacity without breaking modelContextCapacity
  const opaqueRes = trajectoryMetrics({
    trajectory: {
      cascadeId: CID,
      steps: [{ type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', metadata: { createdAt: '2026-12-07T00:00:00Z' } }],
      generatorMetadata: [{
        stepIndices: [0],
        chatModel: {
          selectedModel: 'Gemini 4 Argon (High)',
          responseModel: 'rev19-uic3-internal',
          usage: { inputTokens: '5000', outputTokens: '200', cacheReadTokens: '45000', apiProvider: 24, responseId: 'op1' },
        },
      }],
    },
  });
  assert.equal(opaqueRes.routeMismatch, false);
  assert.equal(opaqueRes.routedModel, 'rev19-uic3-internal');
  assert.equal(opaqueRes.selectedModel, 'Gemini 4 Argon (High)');
  assert.equal(opaqueRes.model, 'Gemini 4 Argon (High)');
  assert.equal(opaqueRes.context.maxTokens, 1048576);

  // 5) metrics-delta picks up routeMismatch / routedModel / cacheRate transitions cleanly
  const baseSnap = { connection: 'live', speed: met, groups: [] };
  const firstReply = buildMetricsBindingReply(baseSnap, { lastSig: 'none' });
  const mutatedReply = buildMetricsBindingReply(
    { ...baseSnap, speed: { ...met, latestCacheRate: 0.5, routeMismatch: false } },
    { lastSig: firstReply.sig }
  );
  assert.notEqual(mutatedReply.unchanged, true);

  // 6) usage.mjs & usage-core.js prioritize responseModelFull over responseModel/modelDisplayName
  const uRows = usageRecords({
    trajectory: {
      steps: [{ type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', metadata: { createdAt: '2026-12-07T00:00:00.000Z' } }],
      generatorMetadata: [{
        stepIndices: [0],
        chatModel: {
          modelDisplayName: 'Gemini 4 Neon (High)',
          responseModel: 'claude-sonnet-4-6',
          responseModelFull: 'claude-sonnet-4-6-20250514',
          usage: { inputTokens: '100', outputTokens: '20', responseId: 'u-full' },
        },
      }],
    },
  }, CID);
  assert.equal(uRows[0].model, 'claude-sonnet-4-6-20250514');
  const ucRec = usageCore.analyzeTrajectoryForUsage({
    trajectory: {
      steps: [{ type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', metadata: { createdAt: '2026-12-07T00:00:00.000Z' } }],
      generatorMetadata: [{
        stepIndices: [0],
        chatModel: {
          modelDisplayName: 'Gemini 4 Neon (High)',
          responseModel: 'claude-sonnet-4-6',
          responseModelFull: 'claude-sonnet-4-6-20250514',
          usage: { inputTokens: 100, outputTokens: 20 },
        },
      }],
    },
  }, {}, CID);
  assert.ok(ucRec.days['2026-12-07'].models['claude-sonnet-4-6-20250514']);

  // 7) MetricsStore caches knownModelEnums from GetUserStatus across transports
  const tmpDir = await fs.mkdtemp(path.join(os.tmpdir(), 'prism-store-enum-'));
  t.after(() => fs.rm(tmpDir, { recursive: true, force: true }));
  const mockClient = {
    server: { mode: 'renderer-proxy' },
    trajectory: async () => normalizeRendererTrajectory(projected, CID, labelMap),
    call: async (method) => {
      if (method === 'GetUserStatus') return normUser;
      if (method === 'RetrieveUserQuotaSummary') {
        return { response: { groups: [{ displayName: 'Claude', buckets: [{ window: '5h', remainingFraction: 0.7 }] }] } };
      }
      return {};
    },
    reader: { summaries: {} },
  };
  const store = new MetricsStore(mockClient, { dataDir: tmpDir });
  await store.refreshQuota(true);
  assert.equal(store.knownModelEnums.get('1035'), 'MODEL_GEMINI_4_NEON_HIGH');
});

test('S109-3: context numerator prioritizes valid API baseline and resists inflated rough estimation on failed/aborted/rate-limited steps', async (t) => {
  // 1) Step 0-1 succeeded (API prompt=100,000 + output=500 = 100,500), then Step 2 failed with inflated rough CWU=440,000 & CW=450,000
  const failedAfterValid = {
    status: 'CASCADE_RUN_STATUS_IDLE',
    contextWindowUsage: { estimatedTokensUsed: 440000, maxContextTokens: 512000, lastStepIndex: 2, estimatedAfterCompaction: false },
    trajectory: {
      cascadeId: CID,
      steps: [
        { type: 'CORTEX_STEP_TYPE_USER_INPUT', status: 'CORTEX_STEP_STATUS_DONE', metadata: { createdAt: '2026-12-07T01:00:00Z' } },
        { type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', status: 'CORTEX_STEP_STATUS_DONE', metadata: { createdAt: '2026-12-07T01:00:05Z' } },
        { type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', status: 'CORTEX_STEP_STATUS_ERROR', metadata: { createdAt: '2026-12-07T01:00:10Z' } },
      ],
      generatorMetadata: [
        {
          stepIndices: [1],
          chatModel: {
            modelDisplayName: 'Gemini 4 Neon (High)',
            chatStartMetadata: { createdAt: '2026-12-07T01:00:01Z', startStepIndex: 0 },
            usage: { inputTokens: '15000', cacheReadTokens: '85000', outputTokens: '500', apiProvider: 24, responseId: 'ok-1' },
          },
        },
        {
          stepIndices: [2],
          chatModel: {
            modelDisplayName: 'Gemini 4 Neon (High)',
            chatStartMetadata: { createdAt: '2026-12-07T01:00:08Z', startStepIndex: 2, contextWindowMetadata: { estimatedTokensUsed: 450000, maxContextTokens: 512000 } },
            usage: { inputTokens: '0', cacheReadTokens: '0', outputTokens: '0', apiProvider: 24, responseId: 'err-2' },
          },
        },
      ],
    },
  };
  const failedRes = trajectoryMetrics(failedAfterValid);
  assert.equal(failedRes.context.usedTokens, 100500, 'failed/zero-prompt step must preserve prior API baseline instead of 440k/450k rough estimate');

  // 2) Aborted/cancelled step without emitting a new generator must still reject inflated failed-step CWU
  const trailingAbortedStep = {
    status: 'CASCADE_RUN_STATUS_IDLE',
    contextWindowUsage: { estimatedTokensUsed: 480000, maxContextTokens: 512000, lastStepIndex: 2, estimatedAfterCompaction: false },
    trajectory: {
      cascadeId: CID,
      steps: [
        { type: 'CORTEX_STEP_TYPE_USER_INPUT', status: 'CORTEX_STEP_STATUS_DONE', metadata: { createdAt: '2026-12-07T01:00:00Z' } },
        { type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', status: 'CORTEX_STEP_STATUS_DONE', metadata: { createdAt: '2026-12-07T01:00:05Z' } },
        { type: 'CORTEX_STEP_TYPE_PLANNER_RESPONSE', status: 'CORTEX_STEP_STATUS_CANCELLED', metadata: { createdAt: '2026-12-07T01:00:12Z' } },
      ],
      generatorMetadata: [
        {
          stepIndices: [1],
          chatModel: {
            modelDisplayName: 'Gemini 4 Neon (High)',
            chatStartMetadata: { createdAt: '2026-12-07T01:00:01Z', startStepIndex: 0 },
            usage: { inputTokens: '20000', cacheReadTokens: '100000', outputTokens: '400', apiProvider: 24, responseId: 'ok-1b' },
          },
        },
      ],
    },
  };
  const abortedRes = trajectoryMetrics(trailingAbortedStep);
  assert.equal(abortedRes.context.usedTokens, 120400, 'cancelled trailing step must preserve 120,400 valid API baseline');

  // 3) DiskStatistics incremental SQLite path matches full trajectoryMetrics.context bit-for-bit
  const dbDir = await fs.mkdtemp(path.join(os.tmpdir(), 'prism-disk-s109-'));
  t.after(() => fs.rm(dbDir, { recursive: true, force: true }));
  const ds = new DiskStatistics({ file: path.join(dbDir, 'stats.sqlite'), conversationId: CID });
  try {
    failedAfterValid.trajectory.steps.forEach((s, i) => ds.addStep(i, s));
    failedAfterValid.trajectory.generatorMetadata.forEach((g, i) => ds.addGenerator(i, g));
    const diskOut = ds.finish({
      status: failedAfterValid.status,
      numTotalSteps: failedAfterValid.trajectory.steps.length,
      numTotalGeneratorMetadata: failedAfterValid.trajectory.generatorMetadata.length,
      contextWindowUsage: failedAfterValid.contextWindowUsage,
    });
    assert.deepEqual(diskOut.metrics.context, failedRes.context);
    assert.deepEqual(safeContext(failedRes.context), failedRes.context);
  } finally {
    ds.close();
  }
});
