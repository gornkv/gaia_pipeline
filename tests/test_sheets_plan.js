// Локально проверяем логику Apps Script без обращения к настоящей таблице.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const context = vm.createContext({});
context.LockService = {getScriptLock: () => ({waitLock() {}, hasLock: () => true, releaseLock() {}})};
context.Utilities = {
  getUuid: () => require('node:crypto').randomUUID(),
  formatDate: (date, zone, format) => format === 'MM-dd HH:mm' ? date.toISOString().slice(5, 16).replace('T', ' ') : date.toISOString().slice(0, format === 'yyyy-MM-dd' ? 10 : 19).replace('T', ' '),
};
vm.runInContext(fs.readFileSync('worker/google_sheets/Code.js', 'utf8'), context);
const fields = vm.runInContext('FIELDS', context);
assert.equal(fields[fields.indexOf('status') + 1], 'score');
assert.equal(fields[fields.indexOf('full_time_sum') + 1], 'tps');
assert.equal(fields[fields.indexOf('full_time_sum') + 2], 'avg_tps');
assert.equal(fields.at(-1), 'min_tps');
let cells = [];
const writes = [];
const preparations = [];
const sheetRegistry = new Map();
const metadataByRow = new WeakMap();
const metadataRows = new Map();
let beforeWrite = null;
context.Sheets = {Spreadsheets: {
  get(book, options) {
    const name = options.ranges[0].split("'")[1];
    const entry = [...sheetRegistry.values()].find(e => e.sheet.getName() === name);
    return {sheets: [{data: options.ranges.map(range => {
      const [, start, end] = range.match(/!A(\d+):[A-Z]+(\d+)$/);
      const rows = entry.getCells().slice(Number(start) - 1, Number(end));
      return {startRow: Number(start) - 1, rowData: rows.map(row => ({values: row.map(value => ({formattedValue: String(value)}))})),
        rowMetadata: rows.map(row => ({developerMetadata: metadataByRow.has(row) ? [{metadataKey: 'job_row', metadataId: metadataByRow.get(row)}] : []}))};
    })}]};
  },
  batchUpdate(body) {
    for (const request of body.requests) {
      if (request.deleteDimension) {
        const range = request.deleteDimension.range;
        const removed = sheetRegistry.get(range.sheetId).getCells().splice(range.startIndex, range.endIndex - range.startIndex);
        for (const row of removed) {
          metadataRows.delete(metadataByRow.get(row));
          metadataByRow.delete(row);
        }
        continue;
      }
      if (request.deleteDeveloperMetadata) {
        const id = request.deleteDeveloperMetadata.dataFilter.developerMetadataLookup.metadataId;
        metadataByRow.delete(metadataRows.get(id).row); metadataRows.delete(id); continue;
      }
      const meta = request.createDeveloperMetadata.developerMetadata;
      const entry = sheetRegistry.get(meta.location.dimensionRange.sheetId);
      const row = entry.getCells()[meta.location.dimensionRange.startIndex];
      const id = Math.max(0, ...metadataRows.keys()) + 1;
      metadataByRow.set(row, id); metadataRows.set(id, {row, entry});
    }
  },
  Values: {batchUpdateByDataFilter(body) {
    if (beforeWrite) {const callback = beforeWrite; beforeWrite = null; callback();}
    for (const item of body.data) {
      const {row, entry} = metadataRows.get(item.dataFilter.developerMetadataLookup.metadataId);
      const values = item.values[0];
      values.forEach((value, i) => {if (value !== null) row[i] = value;});
      const first = values.findIndex(value => value !== null);
      writes.push([entry.getCells().indexOf(row) + 1, first + 1, 1, values.length - first]);
    }
  }},
}};
function makeSheet(getCells = () => cells) {
let filter = null;
const sheetId = sheetRegistry.size + 1;
const sheet = {
  getName: () => `test_sheet_${sheetId}`,
  getSheetId: () => sheetId,
  getParent: () => ({getId: () => 'book'}),
  setName() {},
  getFilter: () => filter,
  getMaxRows: () => 1000,
  getMaxColumns: () => fields.length,
  deleteRow: number => getCells().splice(number - 1, 1),
  getLastColumn: () => Math.max(0, ...getCells().map(row => row.length)),
  getLastRow: () => getCells().length,
  getDataRange: () => ({getValues: () => getCells().map(row => [...row])}),
  setFrozenRows: () => preparations.push('freeze'),
  getRange(row, col, height = 1, width = 1) {
    return {
      getDisplayValues: () => Array.from({length: height}, (_, i) =>
        Array.from({length: width}, (_, j) => String(getCells()[row - 1 + i]?.[col - 1 + j] ?? ''))),
      setValues(values) {
        writes.push([row, col, height, width]);
        values.forEach((valuesRow, i) => valuesRow.forEach((value, j) => {
          getCells()[row - 1 + i] ??= [];
          getCells()[row - 1 + i][col - 1 + j] = value;
        }));
      },
      setValue(value) { this.setValues([[value]]); },
      setNumberFormat() { return this; },
      createFilter() { filter = {width}; },
    };
  },
};
sheetRegistry.set(sheetId, {sheet, getCells});
return sheet;
}
const sheet = makeSheet();
const execute = request => context.executePlan(sheet, request);
execute({action: 'initialize'});
assert.deepEqual(cells[0], Array.from(fields));
const row = Object.fromEntries(Array.from(fields, name => [name, '']));
Object.assign(row, {benchmark: 'gaia', index: '1', model: 'm', feature: 'budget_tracker', experiment_id: 'experiment1'});
cells.push(Array.from(fields, name => row[name]));
const request = {action: 'claim', model: 'm', worker_id: 'alice', exclude_job_ids: []};
const claimed = execute(request);
assert.equal(claimed.worker_id, 'alice');
assert.equal(claimed.experiment_id, 'experiment1');
assert.equal(sheet.getFilter().width, fields.length);
assert.match(claimed.job_id, /^[a-f0-9]{8}$/);
assert.match(claimed.started_at, /^\d\d-\d\d \d\d:\d\d$/);
assert.equal(claimed.heartbeat_at, claimed.started_at);
assert.equal(execute(request).job_id, claimed.job_id);
assert.equal(execute({...request, exclude_job_ids: [claimed.job_id]}), null);
assert.equal(execute({...request, worker_id: 'bob'}), null);
const beforeUpdate = writes.length;
const beforePreparation = preparations.length;
execute({action: 'update', job_id: claimed.job_id, worker_id: 'alice',
  values: {worker_id: 'alice', full_time_sum: '42', max_input_tokens: '1234', tool_calls: '2', score: 0, status: 'running'}});
assert.equal(writes.length, beforeUpdate + 1);
assert.equal(cells[1][fields.indexOf('score')], 0);
assert.deepEqual(writes.at(-1), [2, 7, 1, fields.length - 6]);
assert.equal(preparations.length, beforePreparation);
assert.equal(cells[1][fields.indexOf('full_time_sum')], 42);
assert.equal(cells[1][fields.indexOf('max_input_tokens')], 1234);
assert.equal(cells[1][fields.indexOf('status')], 'running');
assert.equal(cells[1][fields.indexOf('tool_calls')], 2);
execute({action: 'update', job_id: claimed.job_id, worker_id: 'alice', values: {worker_id: 'alice', status: 'running', tps: '12.34', avg_tps: '56,78', min_tps: '4.25', max_input_tokens: '12\u00a0345'}});
assert.equal(cells[1][fields.indexOf('tps')], 12.34);
assert.equal(cells[1][fields.indexOf('avg_tps')], 56.78);
assert.equal(cells[1][fields.indexOf('min_tps')], 4.25);
assert.equal('min_tps' in claimed, false);
assert.equal(cells[1][fields.indexOf('max_input_tokens')], 12345);
assert.throws(() => execute({action: 'update', job_id: claimed.job_id, values: {worker_id: 'bob', status: 'done'}}), /ownership/);
execute({action: 'update', job_id: claimed.job_id, values: {worker_id: 'alice', status: 'done', error: ''}});
execute({action: 'update', job_id: claimed.job_id, values: {worker_id: 'alice', status: 'done', error: ''}});
assert.throws(() => execute({action: 'update', job_id: claimed.job_id, values: {worker_id: 'alice', status: 'running'}}), /ownership/);
assert.equal(cells[1][fields.indexOf('status')], 'done');
assert.equal(cells[1][fields.indexOf('feature')], 'budget_tracker');
cells[1][fields.indexOf('status')] = '';
const retry = execute(request);
assert.equal(retry, null);
const otherWorker = execute({...request, worker_id: 'bob'});
assert.equal(otherWorker.job_id, claimed.job_id);
assert.equal(otherWorker.worker_id, 'bob');
cells[1][fields.indexOf('status')] = '';
assert.equal(execute({...request, exclude_job_ids: [claimed.job_id]}), null);
const nextWorker = execute({...request, worker_id: 'charlie'});
assert.equal(nextWorker.job_id, claimed.job_id);
cells[1][fields.indexOf('status')] = 'interrupted';
assert.equal(execute({...request, worker_id: 'delta'}).job_id, claimed.job_id);
cells[1][fields.indexOf('status')] = 'interrupted';
cells[1][fields.indexOf('worker_id')] = 'another-worker';
assert.equal(execute({...request, worker_id: 'delta', exclude_job_ids: [claimed.job_id]}), null);
cells[1][fields.indexOf('status')] = '';
cells.push(Array.from(fields, name => row[name]));
const freshJob = execute({...request, exclude_job_ids: [claimed.job_id]});
assert.notEqual(freshJob.job_id, claimed.job_id);
assert.equal(cells[1][fields.indexOf('status')], '');
cells[1][fields.indexOf('status')] = 'running';
const batch = cells.slice(1).map(row => ({job_id: row[fields.indexOf('job_id')], values: {
  worker_id: row[fields.indexOf('worker_id')], status: 'running', tool_calls: '9',
}}));
const beforeBatch = writes.length;
execute({action: 'update_many', updates: batch});
assert.equal(writes.length, beforeBatch + 2);
assert.deepEqual(writes.slice(-2), [[2, 7, 1, fields.length - 6], [3, 7, 1, fields.length - 6]]);
execute({action: 'update_many', updates: batch});
assert.equal(cells[1][fields.indexOf('tool_calls')], 9);
assert.equal(cells[2][fields.indexOf('tool_calls')], 9);
const rejected = execute({action: 'update_many', updates: [
  {...batch[0], values: {...batch[0].values, tool_calls: '10'}},
  {...batch[1], values: {...batch[1].values, worker_id: 'wrong-owner'}},
]});
assert.equal(rejected.length, 1);
assert.equal(rejected[0].job_id, batch[1].job_id);
assert.equal(rejected[0].error, 'job_changed');
assert.equal(cells[1][fields.indexOf('tool_calls')], 10);
assert.equal(cells[2][fields.indexOf('tool_calls')], 9);
assert.throws(() => execute({action: 'update', ...batch[1], values: {...batch[1].values, worker_id: 'wrong-owner'}}), /ownership/);
assert.equal(fields[fields.indexOf('job_id') + 1], 'heartbeat_at');
assert.equal(fields[fields.indexOf('tool_calls') + 1], 'tool_time_sum');
assert.equal(fields.includes('result'), false);
cells[0][0] = 'wrong';
assert.throws(() => execute({action: 'initialize'}), /header/);
assert.equal(cells[0][0], 'wrong');
// Настройка не содержит личной таблицы и не перезаписывает существующие свойства.
cells = [];
const properties = new Map();
context.PropertiesService = {getScriptProperties: () => ({
  getProperty: name => properties.get(name) ?? null,
  setProperty: (name, value) => properties.set(name, value),
  deleteProperty: name => properties.delete(name),
})};
assert.throws(() => context.setup(), /Set SPREADSHEET_ID/);
properties.set('SPREADSHEET_ID', 'test-spreadsheet');
properties.set('SHEET_ID', '7');
properties.set('PLAN_GOOGLE_SHEETS_TOKEN', 'existing-secret');
const sheets = new Map([['Jobs', sheet]]);
const grids = new Map([['Jobs', () => cells]]);
const book = {
  getSheetByName: name => sheets.get(name),
  getSheetById(id) { assert.equal(id, 7); return sheet; },
  insertSheet(name) {
    const rows = [];
    const sheet = makeSheet(() => rows);
    sheets.set(name, sheet);
    grids.set(name, () => rows);
    return sheet;
  },
};
const triggers = [];
context.ScriptApp = {
  getProjectTriggers: () => triggers,
  newTrigger(name) {
    return {timeBased() {return this;}, everyMinutes(n) {assert.equal(n, 15); return this;},
      create() {triggers.push({getHandlerFunction: () => name});}};
  },
};
context.SpreadsheetApp = {
  openById(id) {
    assert.equal(id, 'test-spreadsheet');
    return book;
  },
  flush() {},
};
context.setup();
assert.equal(properties.get('PLAN_GOOGLE_SHEETS_TOKEN'), 'existing-secret');
assert.equal(properties.get('SHEET_ID'), '7');
context.setup();
assert.equal(triggers.length, 1);
const experimentFields = Array.from(vm.runInContext('EXPERIMENT_FIELDS', context));
assert.equal(experimentFields.indexOf('repeat') + 1, experimentFields.indexOf('experiment_id'));
grids.get('Experiments')().push(['gaia', '1, 2', 'm, n', 'budget_tracker,voi', 'FLAG=yes', '', '']);
function processAt(date) {
  return context.processExperimentsAndArchive(book, context.PropertiesService.getScriptProperties(), new Date(date));
}
assert.deepEqual({...processAt('2026-10-27T12:00:00Z')}, {created: 4, archived: 0});
assert.equal(cells.length, 5);
const id = grids.get('Experiments')()[1][experimentFields.indexOf('experiment_id')];
assert.match(id, /^[a-f0-9]{8}$/);
for (const job of cells.slice(1)) {
  assert.equal(job[fields.indexOf('experiment_id')], id);
  assert.equal(job[fields.indexOf('feature')], 'budget_tracker,voi');
}
assert.deepEqual(cells.slice(1).map(row => [row[1], row[2]]), [['1','m'],['1','n'],['2','m'],['2','n']]);
assert.equal(processAt('2026-10-27T12:15:00Z').created, 0);
cells[1][fields.indexOf('status')] = 'done';
cells[1][fields.indexOf('started_at')] = '10-25 00:00';
cells[1][fields.indexOf('job_id')] = 'job1';
cells[1][fields.indexOf('worker_id')] = 'worker1';
cells[2][fields.indexOf('status')] = 'running';
cells[2][fields.indexOf('started_at')] = '2026-10-28 00:00:00';
cells[2][fields.indexOf('heartbeat_at')] = '2026-10-29 00:00:00';
cells[3][fields.indexOf('status')] = 'error';
cells[3][fields.indexOf('started_at')] = '2026-10-26 00:00:01';
assert.equal(processAt('2026-10-27T12:30:00Z').archived, 0);
assert.equal(processAt('2026-10-28T00:00:00Z').archived, 1);
assert.equal(grids.get('Completed Jobs')().length, 2);
assert.equal(cells.filter(row => row.some(value => value !== '')).length, 4);
assert.equal(cells.length, 4);
assert.equal(processAt('2026-10-28T23:00:00Z').archived, 0);
assert.equal(processAt('2026-10-29T00:00:00Z').archived, 1);
assert.equal(cells.filter(row => row[fields.indexOf('status')] === 'running').length, 1);
assert.equal(grids.get('Completed Jobs')().length, 3);
// Повторы одной пары sample/model идут подряд; обработанный эксперимент повторно не размножается.
grids.get('Experiments')().push(['gaia', '1,2', 'm,n', 'empty', '', '3', '']);
assert.equal(processAt('2026-10-29T00:01:00Z').created, 12);
const repeatId = grids.get('Experiments')()[2][experimentFields.indexOf('experiment_id')];
const repeated = cells.slice(1).filter(r => r[fields.indexOf('experiment_id')] === repeatId);
assert.equal(repeated.length, 12);
assert.deepEqual(repeated.map(row => [row[1], row[2]]), [
  ['1','m'], ['1','m'], ['1','m'], ['1','n'], ['1','n'], ['1','n'],
  ['2','m'], ['2','m'], ['2','m'], ['2','n'], ['2','n'], ['2','n'],
]);
for (const index of ['1', '2']) for (const model of ['m', 'n']) {
  assert.equal(repeated.filter(r => r[1] === index && r[2] === model).length, 3);
}
assert.equal(processAt('2026-10-29T00:02:00Z').created, 0);
// Короткая декабрьская дата в январе относится к предыдущему году.
const yearBoundary = Object.fromEntries(Array.from(fields, field => [field, '']));
Object.assign(yearBoundary, {status: 'done', started_at: '12-31 23:59', worker_id: 'year-worker', job_id: 'yearjob'});
cells.push(Array.from(fields, field => yearBoundary[field]));
assert.equal(processAt('2027-01-03T00:00:00Z').archived, 2);
const staleRows = [Array.from(fields), ...[
  {status: 'running', heartbeat_at: '12-31 23:58'},
  {status: 'running', heartbeat_at: '01-01 00:00'},
  {status: 'running', heartbeat_at: '01-01 00:30'},
  {status: 'done', heartbeat_at: '12-31 23:00'},
  {status: 'running', started_at: '12-31 23:00'},
].map(row => Array.from(fields, field => row[field] ?? ''))];
context.markStaleJobs(makeSheet(() => staleRows), new Date('2027-01-01T01:00:00Z'));
assert.deepEqual(staleRows.slice(1).map(row => row[fields.indexOf('status')]), ['stale', 'running', 'running', 'done', 'stale']);
assert.equal(staleRows[1][fields.indexOf('error')], 'job:heartbeat_timeout');
assert.equal(staleRows[1][fields.indexOf('heartbeat_at')], '12-31 23:58');
properties.set('LAST_ARCHIVE_DAY', context.Utilities.formatDate(new Date(), 'UTC', 'yyyy-MM-dd'));
const reads = [];
context.SpreadsheetApp = {
  openById: () => ({getSheetByName(name) {
    if (name === 'Jobs') return sheets.get(name);
    assert.equal(name, 'Experiments');
    return {
      getLastRow: () => grids.get(name)().length,
      getRange(row, col, height, width) {
        reads.push([row, col, height, width]);
        return {getDisplayValues: () => grids.get(name)().slice(1)};
      },
    };
  }}),
  flush() {throw new Error('Idle run must not flush or prepare sheets');},
};
assert.deepEqual({...context.maintainPlan()}, {created: 0, archived: 0});
assert.deepEqual(reads, [[2, 1, 2, 7]]);
const releaseClaim = context.acquirePlanSlot('claim', 0);
const releaseUpdate = context.acquirePlanSlot('update', 0);
assert.throws(() => context.acquirePlanSlot('claim', 0), /plan:busy/);
assert.throws(() => context.acquirePlanSlot('update', 0), /plan:busy/);
let drained = false;
context.Utilities.sleep = () => {
  assert.throws(() => context.acquirePlanSlot('claim', 0), /plan:busy/);
  assert.throws(() => context.acquirePlanSlot('update', 0), /plan:busy/);
  releaseClaim();
  releaseUpdate();
  drained = true;
};
const releaseMaintenance = context.acquirePlanSlot('maintenance', 1000);
assert.equal(drained, true);
assert.throws(() => context.acquirePlanSlot('claim', 0), /plan:busy/);
assert.throws(() => context.acquirePlanSlot('update', 0), /plan:busy/);
releaseMaintenance();
assert.deepEqual(JSON.parse(properties.get('PLAN_ACTIVE_OPERATIONS')), {});
context.Utilities.sleep = () => {};
properties.set('PLAN_ACTIVE_OPERATIONS', JSON.stringify({claim: Date.now() + 60000}));
context.ContentService = {MimeType: {JSON: 'application/json'}, createTextOutput: text => ({setMimeType: () => text})};
const traces = [];
context.console = {info: line => traces.push(JSON.parse(line))};
const request_id = '1234567890abcdef1234567890abcdef';
const timedRequest = {token: 'existing-secret', action: 'claim', request_id, model: 'm', worker_id: 'test', exclude_job_ids: []};
const post = () => JSON.parse(context.doPost({postData: {contents: JSON.stringify(timedRequest)}}));
const busy = post();
assert.equal(busy.error, 'plan:busy');
assert.equal(busy.diagnostics.request_id, request_id);
assert.equal(busy.diagnostics.status, 'busy');
assert.equal(busy.diagnostics.lock_held_ms, undefined);
const largeRows = [Array.from(fields), ...Array.from({length: 556}, () =>
  Array.from(fields, field => field === 'model' ? 'other' : ''))];
const largeSheet = makeSheet(() => largeRows);
properties.delete('PLAN_ACTIVE_OPERATIONS');
context.SpreadsheetApp = {openById: () => ({getSheetByName: () => largeSheet}), flush() {}};
const idle = post();
assert.equal(idle.result, null);
assert.equal(idle.diagnostics.jobs_rows, 556);
assert.equal(idle.diagnostics.jobs_metadata_missing, 556);
assert.equal(typeof idle.diagnostics.jobs_reread_ms, 'number');
assert.equal(typeof idle.diagnostics.search_ms, 'number');
assert.deepEqual(traces.at(-1), idle.diagnostics);
assert.ok(!JSON.stringify(traces).includes('existing-secret'));
console.log('Sheets: claim, ownership, filters, experiment expansion, daily archive and trigger checks passed');
// Разрозненный пакет не переписывает промежуточную чужую строку.
const sparseRows = [Array.from(fields), ...['left', 'middle', 'right'].map((id, i) =>
  Array.from(fields, field => ({worker_id: i === 1 ? 'bob' : 'alice', job_id: id,
    status: 'running', score: 0, tool_calls: i === 1 ? 7 : 0}[field] ?? '')))];
const sparseSheet = makeSheet(() => sparseRows);
const sparseWrites = writes.length;
const sparseStats = {};
context.executePlan(sparseSheet, {action: 'update_many', updates: ['left', 'right'].map(job_id =>
  ({job_id, worker_id: 'alice', values: {worker_id: 'alice', status: 'running', tool_calls: '3'}}))}, sparseStats);
assert.equal(sparseStats.jobs_rows, 2);
assert.equal(writes.length, sparseWrites + 2);
assert.deepEqual(writes.slice(-2), [[2, 7, 1, fields.length - 6], [4, 7, 1, fields.length - 6]]);
assert.equal(sparseRows[2][fields.indexOf('worker_id')], 'bob');
assert.equal(sparseRows[2][fields.indexOf('score')], 0);
assert.equal(sparseRows[2][fields.indexOf('tool_calls')], 7);
// Дубликаты и повреждённая соседняя строка не блокируют независимые обновления.
const tolerantRows = [Array.from(fields), ...[
  {worker_id: 'alice', job_id: 'same', model: 'm', status: 'running'},
  {worker_id: 'bad', job_id: 'invalid / id', status: 'unknown', score: 'broken'},
  {worker_id: 'alice', job_id: 'same', model: 'm', status: 'running'},
  {worker_id: 'bob', job_id: 'unique', status: 'running'},
].map(row => Array.from(fields, field => row[field] ?? ''))];
const tolerantSheet = makeSheet(() => tolerantRows);
context.executePlan(tolerantSheet, {action: 'update_many', updates: [
  {job_id: 'same', values: {worker_id: 'alice', status: 'running', heartbeat_at: '11-01 13:00'}},
  {job_id: 'unique', values: {worker_id: 'bob', status: 'done'}},
]});
for (const i of [1, 3]) assert.equal(tolerantRows[i][fields.indexOf('heartbeat_at')], '11-01 13:00');
assert.equal(tolerantRows[2][fields.indexOf('score')], 'broken');
assert.equal(tolerantRows[4][fields.indexOf('status')], 'done');
const claimRows = [Array.from(fields), ...[0, 1].map(() => Array.from(fields, field => ({job_id: 'copy', model: 'm'}[field] ?? '')))];
const claimSheet = makeSheet(() => claimRows);
context.executePlan(claimSheet, {action: 'claim', model: 'm', worker_id: 'alice', exclude_job_ids: []});
assert.equal(claimRows[1][fields.indexOf('worker_id')], 'alice');
assert.equal(claimRows[2][fields.indexOf('worker_id')], 'alice');
assert.equal(context.executePlan(claimSheet, {action: 'claim', model: 'm', worker_id: 'bob', exclude_job_ids: []}), null);
console.log('Sheets: duplicate IDs, malformed neighbours and duplicate claim checks passed');
const lateRows = [Array.from(fields), Array.from(fields, field => ({
  job_id: 'late', worker_id: 'original', status: 'stale', error: 'job:heartbeat_timeout',
}[field] ?? ''))];
const lateSheet = makeSheet(() => lateRows);
assert.deepEqual(Array.from(context.executePlan(lateSheet, {action: 'update_many', updates: [
  {job_id: 'late', values: {worker_id: 'other', status: 'done', score: 1, error: ''}},
]})).map(item => item.error), ['job_changed']);
context.executePlan(lateSheet, {action: 'update_many', updates: [
  {job_id: 'late', values: {worker_id: 'original', status: 'done', score: 1, error: ''}},
]});
assert.equal(lateRows[1][fields.indexOf('status')], 'done');
assert.equal(lateRows[1][fields.indexOf('score')], 1);
assert.equal(lateRows[1][fields.indexOf('error')], '');

// Сортировка именно между чтением и записью: метрика должна последовать за записью.
const sortRows = [Array.from(fields), ...['B', 'A'].map(job_id => Array.from(fields, field => ({job_id, worker_id: 'alice', status: 'running'}[field] ?? '')))];
const sortSheet = makeSheet(() => sortRows);
beforeWrite = () => sortRows.splice(1, 2, sortRows[2], sortRows[1]);
context.executePlan(sortSheet, {action: 'update', job_id: 'B', values: {worker_id: 'alice', status: 'done', score: 1}});
assert.equal(sortRows[1][fields.indexOf('job_id')], 'A');
assert.equal(sortRows[1][fields.indexOf('status')], 'running');
assert.equal(sortRows[2][fields.indexOf('job_id')], 'B');
assert.equal(sortRows[2][fields.indexOf('status')], 'done');
assert.equal(sortRows[2][fields.indexOf('score')], 1);
console.log('Sheets: sorting between read and write preserves job identity');
context.executePlan(sortSheet, {action: 'update', job_id: 'B', values: {worker_id: 'alice', status: 'error', error: 'job:timeout', score: 0}});
assert.equal(sortRows[2][fields.indexOf('status')], 'error');
assert.equal(sortRows[2][fields.indexOf('score')], 0);
assert.equal(sortRows[2][fields.indexOf('error')], 'job:timeout');


const interrupted = {job_id: 'B', values: {worker_id: 'alice', status: 'interrupted', score: '0', error: 'job:interrupted'}};
sortRows[2][fields.indexOf('status')] = 'running';
context.executePlan(sortSheet, {action: 'update', ...interrupted});
const beforeRetry = writes.length;
assert.deepEqual(Array.from(context.executePlan(sortSheet, {action: 'update_many', updates: [interrupted]})), []);
assert.equal(writes.length, beforeRetry);
context.executePlan(sortSheet, {action: 'update', ...interrupted, values: {...interrupted.values, error: 'backend:exited'}});
assert.equal(writes.length, beforeRetry + 1);
assert.equal(sortRows[2][fields.indexOf('error')], 'backend:exited');
