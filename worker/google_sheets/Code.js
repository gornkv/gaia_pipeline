// В Script Properties задайте SPREADSHEET_ID, SHEET_ID и PLAN_GOOGLE_SHEETS_TOKEN.
// Все worker должны обращаться к одному развёртыванию этого проекта.
const FIELDS = [
  'benchmark', 'index', 'model', 'feature', 'feature_envs', 'experiment_id',
  'worker_id', 'job_id', 'heartbeat_at', 'status', 'score', 'error', 'max_input_tokens', 'tool_calls',
  'tool_time_sum', 'tool_timeouts', 'started_at', 'full_time_sum',
  'tps', 'avg_tps', 'avg_job_time_limit', 'avg_tool_count', 'avg_tool_time', 'jobs_count', 'min_tps',
];
const OUTPUT_FIELDS = FIELDS.slice(6);
const NUMERIC_FIELDS = new Set(['score', 'max_input_tokens', 'tool_calls', 'tool_time_sum', 'tool_timeouts',
  'full_time_sum', 'tps', 'avg_tps', 'min_tps', 'avg_job_time_limit', 'avg_tool_count', 'avg_tool_time', 'jobs_count']);
const EXPERIMENT_FIELDS = ['benchmark', 'samples', 'models', 'features', 'feature_envs', 'repeat', 'experiment_id'];

function planValue(field, value) {
  if (value === '') return '';
  if (!NUMERIC_FIELDS.has(field)) return String(value);
  const number = Number(String(value).replace(/\s/g, '').replace(',', '.'));
  return Number.isFinite(number) ? number : String(value);
}

function initializeSheet(sheet, fields) {
  const width = Math.max(sheet.getLastColumn(), fields.length);
  const header = sheet.getRange(1, 1, 1, width).getDisplayValues()[0];
  if (header.every(value => value === '')) {
    sheet.getRange(1, 1, 1, fields.length).setValues([fields]);
  } else if (fields.some((field, i) => header[i] !== field) || header.slice(fields.length).some(Boolean)) {
    throw new Error('invalid plan header');
  }
  sheet.setFrozenRows(1);
  if (!sheet.getFilter()) sheet.getRange(1, 1, sheet.getMaxRows(), fields.length).createFilter();
  return sheet;
}

function planSheets(book, config) {
  const jobs = book.getSheetByName('Jobs') || book.getSheetById(Number(config.getProperty('SHEET_ID') || '0')) || book.insertSheet('Jobs');
  jobs.setName('Jobs');
  return {
    jobs: initializeSheet(jobs, FIELDS),
    completed: initializeSheet(book.getSheetByName('Completed Jobs') || book.insertSheet('Completed Jobs'), FIELDS),
    experiments: initializeSheet(book.getSheetByName('Experiments') || book.insertSheet('Experiments'), EXPERIMENT_FIELDS),
  };
}

function appendRows(sheet, rows) {
  if (!rows.length) return;
  const start = sheet.getLastRow() + 1;
  const missing = start + rows.length - 1 - sheet.getMaxRows();
  if (missing > 0) sheet.insertRowsAfter(sheet.getMaxRows(), missing);
  sheet.getRange(start, 1, rows.length, rows[0].length).setValues(rows.map(row => row.map((value, i) => planValue(FIELDS[i], value))));
}

function readRows(sheet, fields) {
  const count = sheet.getLastRow() - 1;
  return count > 0 ? sheet.getRange(2, 1, count, fields.length).getDisplayValues() : [];
}

function measure(stats, phase, run) {
  const started = Date.now();
  try {
    return run();
  } finally {
    stats[phase] = (stats[phase] || 0) + Date.now() - started;
  }
}

function readJobRows(sheet, fields = FIELDS, stats = {}, numbers = null) {
  const count = numbers ? numbers.length : Math.max(0, sheet.getLastRow() - 1);
  const key = sheet.getName() === 'Experiments' ? 'experiments' : 'jobs';
  stats[key + '_rows'] = count;
  stats[key + '_columns'] = fields.length;
  if (!count) return [];
  const book = sheet.getParent().getId();
  const runs = [];
  for (const number of numbers || [2]) {
    const last = runs[runs.length - 1];
    if (last && last[1] + 1 === number) last[1] = number;
    else runs.push([number, numbers ? number : count + 1]);
  }
  const read = () => {
    const name = sheet.getName().replace(/'/g, "''");
    const endColumn = String.fromCharCode(64 + fields.length);
    const data = Sheets.Spreadsheets.get(book, {
      ranges: runs.map(([start, end]) => `'${name}'!A${start}:${endColumn}${end}`),
      fields: 'sheets(data(startRow,rowData(values(formattedValue)),rowMetadata(developerMetadata(metadataId,metadataKey))))',
    }).sheets[0].data;
    const grids = new Map(data.map(grid => [grid.startRow, grid]));
    return runs.flatMap(([start, end]) => {
      const grid = grids.get(start - 1);
      return Array.from({length: end - start + 1}, (_, i) => ({
        cells: fields.map((_, j) => grid.rowData?.[i]?.values?.[j]?.formattedValue || ''),
        number: start + i,
        metadataId: grid.rowMetadata?.[i]?.developerMetadata?.find(item => item.metadataKey === 'job_row')?.metadataId,
      }));
    });
  };
  let rows = measure(stats, key + '_read_ms', read);
  const missing = rows.filter(row => row.metadataId === undefined && row.cells.some(Boolean));
  stats[key + '_metadata_missing'] = (stats[key + '_metadata_missing'] || 0) + missing.length;
  if (missing.length) {
    withPlanLock(() => {
      rows = measure(stats, key + '_reread_ms', read);
      const unmarked = rows.filter(row => row.metadataId === undefined && row.cells.some(Boolean));
      if (!unmarked.length) return;
      measure(stats, key + '_metadata_ms', () => Sheets.Spreadsheets.batchUpdate({requests: unmarked.map(row => ({createDeveloperMetadata: {developerMetadata: {
        metadataKey: 'job_row', visibility: 'DOCUMENT',
        location: {dimensionRange: {sheetId: sheet.getSheetId(), dimension: 'ROWS', startIndex: row.number - 1, endIndex: row.number}},
      }}}))}, book));
      rows = measure(stats, key + '_reread_ms', read);
    });
  }
  return rows;
}

function writeJobRows(sheet, changes) {
  if (!changes.length) return;
  const width = sheet.getMaxColumns();
  Sheets.Spreadsheets.Values.batchUpdateByDataFilter({valueInputOption: 'RAW', data: changes.map(({metadataId, values}) => ({
    dataFilter: {developerMetadataLookup: {metadataId}}, majorDimension: 'ROWS',
    values: [[...values, ...Array(Math.max(0, width - values.length)).fill(null)]],
  }))}, sheet.getParent().getId());
}

function installTrigger() {
  if (!ScriptApp.getProjectTriggers().some(trigger => trigger.getHandlerFunction() === 'maintainPlan')) {
    ScriptApp.newTrigger('maintainPlan').timeBased().everyMinutes(15).create();
  }
}

function deleteEmptyRows(sheet) {
  const rows = sheet.getDataRange().getValues();
  const requests = [];
  for (let end = rows.length; end > 1;) {
    if (rows[end - 1].some(value => value !== '')) { end--; continue; }
    let start = end - 1;
    while (start > 1 && rows[start - 1].every(value => value === '')) start--;
    requests.push({deleteDimension: {range: {
      sheetId: sheet.getSheetId(), dimension: 'ROWS', startIndex: start, endIndex: end,
    }}});
    end = start;
  }
  if (requests.length) Sheets.Spreadsheets.batchUpdate({requests}, sheet.getParent().getId());
}

function planTimestamp(value, now) {
  let timestamp = Date.parse((value.length === 11 ? now.getUTCFullYear() + '-' + value : value).replace(' ', 'T') + 'Z');
  if (value.length === 11 && timestamp > now.getTime()) timestamp = Date.parse((now.getUTCFullYear() - 1) + '-' + value.replace(' ', 'T') + 'Z');
  return timestamp;
}

function markStaleJobs(sheet, now, stats) {
  const status = FIELDS.indexOf('status'), heartbeat = FIELDS.indexOf('heartbeat_at');
  const changes = readJobRows(sheet, FIELDS, stats).filter(({cells}) => cells[status] === 'running'
    && now.getTime() - planTimestamp(cells[heartbeat] || cells[FIELDS.indexOf('started_at')], now) > 3600000);
  writeJobRows(sheet, changes.map(({metadataId}) => ({metadataId, values: FIELDS.map(field =>
    field === 'status' ? 'stale' : field === 'error' ? 'job:heartbeat_timeout' : null),
  })));
}

function processExperimentsAndArchive(book, config, now = new Date(), stats = {}) {
  measure(stats, 'stale_ms', () => markStaleJobs(book.getSheetByName('Jobs'), now, stats));
  const experimentsStarted = Date.now();
  const experiments = book.getSheetByName('Experiments');
  let created = 0;
  const list = value => value.split(',').map(item => item.trim()).filter(Boolean);
  const pending = readRows(experiments, EXPERIMENT_FIELDS).some(cells => !cells[6] && cells[0] && cells[1] && cells[2]);
  (pending ? readJobRows(experiments, EXPERIMENT_FIELDS, stats) : []).forEach(({cells, metadataId}) => {
    const [benchmark, samples, models, features, featureEnvs, repeat, existingId] = cells;
    if (existingId || !benchmark || !samples || !models) return;
    const id = Utilities.getUuid().replace(/-/g, '').slice(0, 8);
    const rows = list(samples).flatMap(index => list(models).flatMap(model => Array.from({length: Number(repeat || 1)}, () => {
      const values = {benchmark, index, model, feature: features, feature_envs: featureEnvs, experiment_id: id};
      return FIELDS.map(field => values[field] || '');
    })));
    measure(stats, 'append_jobs_ms', () => appendRows(book.getSheetByName('Jobs'), rows));
    stats.created = created + rows.length;
    measure(stats, 'write_experiment_id_ms', () =>
      writeJobRows(experiments, [{metadataId, values: [...Array(6).fill(null), id]}]));
    created += rows.length;
  });

  stats.experiments_ms = Date.now() - experimentsStarted;
  const day = Utilities.formatDate(now, 'UTC', 'yyyy-MM-dd');
  let archived = 0;
  if (config.getProperty('LAST_ARCHIVE_DAY') !== day) measure(stats, 'archive_ms', () => {
    const jobs = book.getSheetByName('Jobs');
    const completed = book.getSheetByName('Completed Jobs');
    const cutoff = Date.parse(day + 'T00:00:00Z') - 2 * 86400000;
    const rows = readJobRows(jobs, FIELDS, stats);
    const status = FIELDS.indexOf('status'), started = FIELDS.indexOf('started_at');
    const archive = rows.filter(({cells}) => {
      if (!['done', 'error', 'interrupted', 'stale'].includes(cells[status])) return false;
      const value = cells[started];
      // В короткой дате год восстанавливается как ближайший прошедший; архивируем ежедневно.
      return planTimestamp(value, now) <= cutoff;
    });
    // Если копирование удалось, а удаление прервалось, следующий запуск не дублирует архив.
    const key = cells => cells[FIELDS.indexOf('worker_id')] + '/' + cells[FIELDS.indexOf('job_id')];
    const existing = new Set(readRows(completed, FIELDS).map(key));
    appendRows(completed, archive.filter(({cells}) => !existing.has(key(cells))).map(({cells}) => cells));
    SpreadsheetApp.flush();
    writeJobRows(jobs, archive.map(({metadataId}) => ({metadataId, values: FIELDS.map(() => '')})));
    deleteEmptyRows(jobs);
    archived = archive.length;
    config.setProperty('LAST_ARCHIVE_DAY', day);
  });
  return {created, archived};
}

function withPlanLock(run) {
  const lock = LockService.getScriptLock();
  lock.waitLock(1000);
  try {
    return run();
  } finally {
    lock.releaseLock();
  }
}

function acquirePlanSlot(key, waitMs) {
  const config = PropertiesService.getScriptProperties();
  const property = 'PLAN_ACTIVE_OPERATIONS';
  const deadline = Date.now() + waitMs;
  // Срок больше лимита исполнения Apps Script, чтобы освободить допуск после аварийного завершения.
  const ticket = Date.now() + 7 * 60000;
  let reserved = false;
  const release = () => withPlanLock(() => {
    const slots = JSON.parse(config.getProperty(property) || '{}');
    if (slots[key] === ticket) {
      delete slots[key];
      config.setProperty(property, JSON.stringify(slots));
    }
  });
  try {
    do {
      const acquired = withPlanLock(() => {
        const slots = JSON.parse(config.getProperty(property) || '{}');
        const now = Date.now();
        if (key === 'maintenance') {
          if (!reserved && slots.maintenance > now) return false;
          if (!reserved) {
            slots.maintenance = ticket;
            config.setProperty(property, JSON.stringify(slots));
            reserved = true;
          }
          return !(slots.claim > now || slots.update > now);
        }
        if (slots.maintenance > now || slots[key] > now) return false;
        slots[key] = ticket;
        config.setProperty(property, JSON.stringify(slots));
        return true;
      });
      if (acquired) return release;
      if (Date.now() >= deadline) break;
      Utilities.sleep(100);
    } while (true);
    throw new Error('plan:busy');
  } catch (error) {
    if (reserved) release();
    throw error;
  }
}

function maintainPlan() {
  const stats = {action: 'maintain', status: 'lock_timeout'};
  const started = Date.now();
  let release;
  try {
    release = measure(stats, 'lock_wait_ms', () => acquirePlanSlot('maintenance', 20000));
    stats.status = 'error';
    const config = PropertiesService.getScriptProperties();
    const result = processExperimentsAndArchive(SpreadsheetApp.openById(config.getProperty('SPREADSHEET_ID')), config, new Date(), stats);
    stats.status = 'ok';
    Object.assign(stats, result);
    return result;
  } finally {
    try {
      if (stats.created || stats.archived) measure(stats, 'flush_ms', () => SpreadsheetApp.flush());
    } finally {
      finishPlanTrace(release, stats, started);
    }
  }
}

function finishPlanTrace(release, stats, started) {
  if (release) {
    stats.lock_held_ms = Date.now() - started - stats.lock_wait_ms;
    release();
  }
  stats.server_ms = Date.now() - started;
  console.info(JSON.stringify(stats));
}

// Запустите один раз из редактора: Google запросит разрешение работать с таблицей.
function setup() {
  const config = PropertiesService.getScriptProperties();
  // Привязка к таблице хранится в свойствах конкретного проекта, а не в публикуемом коде.
  if (!config.getProperty('SPREADSHEET_ID')) throw new Error('Set SPREADSHEET_ID in Script Properties');
  if (!config.getProperty('PLAN_GOOGLE_SHEETS_TOKEN')) {
    // При переименовании сохраняем уже выданный секрет.
    config.setProperty('PLAN_GOOGLE_SHEETS_TOKEN', config.getProperty('PLAN_TOKEN') || Utilities.getUuid() + Utilities.getUuid());
    config.deleteProperty('PLAN_TOKEN');
  }
  const release = acquirePlanSlot('maintenance', 20000);
  try {
    planSheets(SpreadsheetApp.openById(config.getProperty('SPREADSHEET_ID')), config);
    installTrigger();
    SpreadsheetApp.flush();
  } finally {
    release();
  }
}

function doPost(e) {
  let result, stats, started, release;
  try {
    const request = JSON.parse(e.postData.contents);
    const config = PropertiesService.getScriptProperties();
    const token = config.getProperty('PLAN_GOOGLE_SHEETS_TOKEN') || config.getProperty('PLAN_TOKEN');
    if (!token || request.token !== token) throw new Error('unauthorized');
    const action = ['claim', 'update', 'update_many', 'initialize'].includes(request.action) ? request.action : 'unknown';
    const requestId = typeof request.request_id === 'string' && /^[a-f0-9]{32}$/.test(request.request_id)
      ? request.request_id : Utilities.getUuid().replace(/-/g, '');
    stats = {request_id: requestId, action, status: 'busy'};
    started = Date.now();
    if (action === 'unknown') throw new Error('unknown action');
    const book = SpreadsheetApp.openById(config.getProperty('SPREADSHEET_ID'));
    const sheet = book.getSheetByName('Jobs') || book.getSheetById(Number(config.getProperty('SHEET_ID') || '0'));
    if (!sheet) throw new Error('sheet not found');
    const slot = action === 'initialize' || sheet.getLastRow() === 0 ? 'maintenance' : action === 'claim' ? 'claim' : 'update';
    release = measure(stats, 'lock_wait_ms', () => acquirePlanSlot(slot, 1000));
    stats.status = 'error';
    result = {ok: true, result: executePlan(sheet, request, stats)};
    measure(stats, 'flush_ms', () => SpreadsheetApp.flush());
    stats.status = 'ok';
  } catch (error) {
    result = {ok: false, error: error.message};
  } finally {
    if (stats) finishPlanTrace(release, stats, started);
  }
  if (stats) result.diagnostics = stats;
  return ContentService.createTextOutput(JSON.stringify(result))
    .setMimeType(ContentService.MimeType.JSON);
}

function executePlan(sheet, request, stats = {}) {
  // Пустая шапка создаётся автоматически; непустую ошибочную шапку не затираем.
  let lastRow = sheet.getLastRow();
  if (request.action === 'initialize' || lastRow === 0) {
    initializeSheet(sheet, FIELDS);
    if (request.action === 'initialize') return null;
    lastRow = sheet.getLastRow();
  }
  const updates = request.action === 'update_many' ? request.updates : [request];
  let numbers = null;
  if (request.action !== 'claim') {
    const ids = new Set(updates.map(item => item.job_id));
    numbers = lastRow < 2 || !ids.size ? [] : measure(stats, 'job_id_lookup_ms', () =>
      sheet.getRange(2, FIELDS.indexOf('job_id') + 1, lastRow - 1, 1).getDisplayValues().flatMap(
        ([id], i) => id && ids.has(id) ? [i + 2] : []));
  }
  const jobs = readJobRows(sheet, FIELDS, stats, numbers).filter(({cells}) => cells.some(Boolean)).map(({cells, metadataId}) => ({
    row: Object.fromEntries(FIELDS.map((field, j) => [field, cells[j]])), metadataId,
  }));
  const searchStarted = Date.now();
  function update(changes) {
    stats.search_ms = Date.now() - searchStarted;
    const updates = new Map(changes.map(change => [change.job.metadataId, change]));
    const rows = Array.from(updates.values()).filter(({job, values}) => {
      // Повтор interrupted не должен заново записывать данные прежнего владельца.
      return job.row.status !== 'interrupted' || values.status !== 'interrupted'
        || Object.entries(values).some(([field, value]) => planValue(field, value) !== planValue(field, job.row[field]));
    });
    stats.written_rows = rows.length;
    measure(stats, 'write_ms', () => writeJobRows(sheet, rows.map(({job, values}) => {
      const row = {...job.row, ...values};
      return {metadataId: job.metadataId,
        // null пропускает входные столбцы; расположение строки Google определяет атомарно по метке.
        values: [...Array(6).fill(null), ...OUTPUT_FIELDS.map(field => planValue(field, row[field]))],
      };
    })));
  }
  const now = Utilities.formatDate(new Date(), 'UTC', 'MM-dd HH:mm');
  if (request.action === 'claim') {
    const excluded = new Set(request.exclude_job_ids);
    const claimed = jobs.find(({row}) => row.status === 'running' && row.model === request.model
      && row.worker_id === request.worker_id && !excluded.has(row.job_id));
    if (claimed) {
      stats.search_ms = Date.now() - searchStarted;
      const {min_tps, ...row} = claimed.row;
      return row;
    }
    const job = jobs.find(({row}) => (!row.status || row.status === 'interrupted') && row.model === request.model
      && row.worker_id !== request.worker_id && !excluded.has(row.job_id)
      && (!row.job_id || /^[a-zA-Z0-9]+(?:-[0-9]+)?$/.test(row.job_id))
      && !jobs.some(other => row.job_id && other.row.job_id === row.job_id && other.row.status === 'running'));
    if (!job) {
      stats.search_ms = Date.now() - searchStarted;
      return null;
    }
    let id = job.row.job_id;
    if (!id) {
      do { id = Utilities.getUuid().replace(/-/g, '').slice(0, 8); }
      while (jobs.some(({row}) => row.job_id === id));
    }
    const values = Object.fromEntries(OUTPUT_FIELDS.map(field => [field, '']));
    Object.assign(values, {job_id: id, status: 'running', worker_id: request.worker_id, started_at: now, heartbeat_at: now});
    const copies = job.row.job_id ? jobs.filter(other => other.row.worker_id === job.row.worker_id
      && other.row.job_id === job.row.job_id && other.row.status === job.row.status) : [job];
    update(copies.map(job => ({job, values})));
    const {min_tps, ...row} = {...job.row, ...values};
    return row;
  }
  if (!['update', 'update_many'].includes(request.action)) throw new Error('unknown action');
  stats.updates = updates.length;
  const rejected = [];
  const changes = updates.flatMap(item => {
    const owner = item.worker_id || item.values.worker_id;
    const matches = jobs.filter(({row}) => row.worker_id === owner && row.job_id === item.job_id
      && (['running', 'stale'].includes(row.status) || row.status === item.values.status
        || row.status === 'done' && item.values.status === 'error' && item.values.error)
      && row.worker_id === item.values.worker_id);
    if (!matches.length) {
      if (request.action === 'update') throw new Error('job ownership changed');
      rejected.push({job_id: item.job_id, error: 'job_changed'});
      return [];
    }
    if (Object.keys(item.values).some(field => !OUTPUT_FIELDS.includes(field))) throw new Error('invalid output field');
    return matches.map(job => ({job, values: item.values}));
  });
  stats.rejected = rejected.length;
  update(changes);
  return request.action === 'update_many' ? rejected : null;
}
