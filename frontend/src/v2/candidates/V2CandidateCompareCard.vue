<script setup lang="ts">
import { computed } from 'vue'
import { formatAmount } from '../../listings'
import { parseCandidateComparison } from './comparison'

const props = defineProps<{ details: unknown }>()
const result = computed(() => parseCandidateComparison(props.details))
const classes: Record<string, string> = {
  qualified: '合格',
  incomplete: '待补全',
  excluded: '排除',
  criteria_missing: '缺少条件',
}
const statuses: Record<string, string> = {
  snapshot: '历史快照，待核实',
  local_only: '本地记录',
  verified: '已取得来源记录',
  timeout: '核验超时',
  not_found: '来源未命中',
  off_market: '明确下架',
  unavailable: '来源不可用',
}
const fees: Record<string, string> = {
  monthly_management_fee_cny: '月管理费',
  agency_fee_cny: '中介费',
  deposit_cny: '押金',
}
</script>

<template>
  <div v-if="result" class="v2-card-body">
    <p>
      比较 {{ result.total }} 套 · 合格 {{ result.qualified_count }} · 待补全
      {{ result.incomplete_count }} · 排除 {{ result.excluded_count }}
    </p>
    <p>
      统计范围：{{
        result.stats_scope === 'full_workspace' ? '全工作区' : '所选全部房源'
      }}；
      {{
        result.display_scope === 'page'
          ? `当前展示第 ${result.page} 页`
          : '展示全部'
      }}。
    </p>
    <p v-if="result.cheapest_qualified">
      合格最低：{{ result.cheapest_qualified.title }} ·
      {{ formatAmount(result.cheapest_qualified.monthly_rent_cny) }} 元/月
    </p>
    <p v-if="result.cheapest_pending">
      待补全最低：{{ result.cheapest_pending.title }} ·
      {{ formatAmount(result.cheapest_pending.monthly_rent_cny) }} 元/月
    </p>
    <ul class="v2-write-item-list">
      <li v-for="item in result.items" :key="item.id">
        <strong
          >{{ item.title }} ·
          {{ classes[item.classification] || '待核对' }}</strong
        >
        <p>
          {{ formatAmount(item.monthly_rent_cny) }} 元/月 ·
          {{ item.source_name }} · {{ item.snapshot_date }} ·
          {{ statuses[item.verification.status] || '待核实' }}
          <span v-if="item.verification.quote_conflict"> · 报价冲突</span>
          <span v-if="item.verification.snapshot_freshness === 'stale'">
            · 快照已过期</span
          >
          <span
            v-else-if="item.verification.snapshot_freshness === 'historical'"
          >
            · 历史快照</span
          >
        </p>
        <p>
          月已知 {{ formatAmount(item.known_costs.monthly_known_total_cny) }} 元
          · 首月已知
          {{ formatAmount(item.known_costs.first_month_known_outlay_cny) }} 元 ·
          缺项
          {{
            item.known_costs.unknown_fields
              .map((f) => fees[f] || f)
              .join('、') || '无'
          }}
        </p>
        <p>
          通勤：{{
            item.commute.status === 'estimated' &&
            item.commute.duration_seconds !== null
              ? `约 ${Math.ceil(item.commute.duration_seconds / 60)} 分钟（${item.commute.source === 'demo' ? '演示估算' : '路线估算'}）`
              : '未知或未测算'
          }}
        </p>
        <p v-if="item.reasons.length">{{ item.reasons.join('；') }}</p>
      </li>
    </ul>
  </div>
  <p v-else class="v2-tool-status-message">比较结果不可用，请核对房源范围。</p>
</template>
